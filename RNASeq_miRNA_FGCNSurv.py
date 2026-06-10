import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
import sys
sys.path.append(".")
import numpy as np
import torch
import random
import math
import os
os.environ['PYTHONHASHSEED'] = '42'

import time
from neural_network import Graph_Survival_Analysis
from es_optimizer import ESOptimizer
from sklearn import preprocessing
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR
from cython_utils.metrics import cindex_cython
from cython_utils.auc_utils import compute_auc 
from cython_utils.risk_matrix import build_risk_matrix
import cython_utils.loss_utils as cython_loss
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
torch.use_deterministic_algorithms(True)


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
   
def build_risk_matrix_gpu(ytime_tensor):

    # 确保输入是CUDA张量
    if not isinstance(ytime_tensor, torch.Tensor):
        ytime_tensor = torch.tensor(ytime_tensor, dtype=torch.float64, device='cuda')
    else:
        ytime_tensor = ytime_tensor.to(dtype=torch.float64, device='cuda')
    
    # 展平输入张量
    ytime = ytime_tensor.flatten()
    n = ytime.shape[0]
    
    # 使用广播机制创建比较矩阵
    # 将生存时间扩展为行向量 (1, n) 和列向量 (n, 1)
    ytime_row = ytime.unsqueeze(0)  # 形状: [1, n]
    ytime_col = ytime.unsqueeze(1)  # 形状: [n, 1]
    
    # 比较: ytime_row >= ytime_col
    # 由于广播机制，结果形状为 [n, n]
    R = (ytime_row >= ytime_col).to(torch.int32)
    
    return R

def CIndex(pred, ytime_test, ystatus_test):
    pred = np.ascontiguousarray(pred.ravel(), dtype=np.float64)
    ytime = np.ascontiguousarray(ytime_test, dtype=np.float64)
    ystatus = np.ascontiguousarray(ystatus_test, dtype=np.int32)
    return cindex_cython(pred, ytime, ystatus)


def AUC(pred, ytime_test, ystatus_test):
    # 确保数据类型匹配
    pred = np.squeeze(pred).astype(np.float64)
    ytime = ytime_test.astype(np.float64)
    ystatus = ystatus_test.astype(np.int32)
    return compute_auc(pred, ytime, ystatus)


if __name__ == '__main__':
    set_seed(1)  
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    data_base_path = "E:/BEDFSurv/BRCA"
    clinical_dataframe = pd.read_csv(data_base_path + "/clinical.csv")
    RNASeq_dataframe = pd.read_csv(data_base_path + "/RNASeq.csv")
    miRNA_dataframe = pd.read_csv(data_base_path + "/miRNA.csv")
    print(f"RNASeq行数：{RNASeq_dataframe.shape[0]},RNASeq列数：{RNASeq_dataframe.shape[1]}")
    print(f"miRNA行数：{miRNA_dataframe.shape[0]}, miRNA列数：{miRNA_dataframe.shape[1]}")
    # 设置随机种子
    # random.seed(1)
    # torch.manual_seed(1)
    # np.random.seed(1)
    
  
    RNASeq_feature = np.array(RNASeq_dataframe)
    miRNA_feature = np.array(miRNA_dataframe)
    clinical_feature = np.array(clinical_dataframe)
    
    ystatus = np.squeeze(clinical_feature[:, 0])
    ytime = np.squeeze(clinical_feature[:, 1])
    
    max_cind_list = []
    max_auc_list = []
  
    n_splits = 10
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=1)
    
    for fold, (train_index, val_index) in enumerate(skf.split(np.arange(len(ystatus)), ystatus)):
        seed = 1 + fold
        set_seed(seed)
        print(f"\n===== 开始训练第 {fold+1} 折 =====")
        
        # 数据划分
        RNASeq_train, RNASeq_val = RNASeq_feature[train_index], RNASeq_feature[val_index]
        miRNA_train, miRNA_val = miRNA_feature[train_index], miRNA_feature[val_index]
        ystatus_train, ystatus_val = ystatus[train_index], ystatus[val_index]
        ytime_train, ytime_val = ytime[train_index], ytime[val_index]
        
        # 转换为PyTorch张量
        RNASeq_train_tensor = torch.tensor(RNASeq_train, dtype=torch.float).to(device)
        miRNA_train_tensor = torch.tensor(miRNA_train, dtype=torch.float).to(device)
        RNASeq_val_tensor = torch.tensor(RNASeq_val, dtype=torch.float).to(device)
        miRNA_val_tensor = torch.tensor(miRNA_val, dtype=torch.float).to(device)
        
        # 初始化模型
        model = Graph_Survival_Analysis(
                RNASeq_dim=RNASeq_feature.shape[1], 
                miRNA_dim=miRNA_feature.shape[1],
                dim=150,
                device=device,
                k=6,
                train_scale_factor=0.14371579097343606,
                val_scale_factor= 0.36112808047524,
                rnaseq_num_heads=25,
                mirna_num_heads=25,
                caf_num_heads=10,
                RNASeq_reduction=16,
                miRNA_reduction=4
            ).to(device)
            
        # 分离参数
        es_params = model.get_es_params()
        adam_params = model.get_adam_params()
         
        # 预计算图结构
        with torch.no_grad():
            W_Gene_train = model.build_graph(RNASeq_train_tensor, is_train=True)
            W_miRNA_train = model.build_graph(miRNA_train_tensor, is_train=True)

            weights = torch.softmax(torch.stack([model.gene_weight, model.mirna_weight]), dim=0)
            W_train = weights[0] * W_Gene_train + weights[1] * W_miRNA_train  
       
            S_train = model.get_normalized_graph(W_train)


            W_Gene_val = model.build_graph(RNASeq_val_tensor, is_train=False)
            W_miRNA_val = model.build_graph(miRNA_val_tensor, is_train=False)
      
        # 初始化优化器
        es_optimizer = ESOptimizer(
                    params=es_params,
                    population_size=32,
                    sigma=0.37942622739658244,
                    lr= 0.19820756378957366,
                    elite_ratio= 0.16859576504224036,
                    device=device,
                )
        es_optimizer.set_base_graphs(W_Gene_train, W_miRNA_train)
     
        optimizer = torch.optim.Adam([
        {'params': model.RNASeq_encoding.parameters(), 'lr': 6.52117824267508e-05 },
        {'params': model.miRNA_encoding.parameters(), 'lr':1.1008969702882846e-06},
        {'params': model.caf.parameters(), 'lr': 3.480259109793669e-05},
        {'params': model.GCN_feature_fusion.parameters(), 'lr':0.0038748201824124577},
    ], weight_decay= 0.0037794100925341405)
      
        # 学习率调度器
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 
            mode='max', 
            factor=0.7,
            patience=5,
            threshold=0.001
        )

        best_val_cindex=0
        max_auc=0
        best_iter = 0
      
        # 训练循环
        for iter in range(1, 101):
            model.train()
          
            # ===== 1. ES优化CAF参数 =====
            current_fitness = es_optimizer.step(
                model, 
                RNASeq_train_tensor, 
                miRNA_train_tensor,       
                ytime_train, 
                ystatus_train
            )
           
            # ===== 2. Adam优化非CAF参数 =====
            optimizer.zero_grad()
            with torch.no_grad():
                weights = torch.softmax(torch.stack([model.gene_weight, model.mirna_weight]), dim=0)
                W_train = weights[0] * W_Gene_train + weights[1] * W_miRNA_train
              
                S_train = model.get_normalized_graph(W_train)
            
            # 准备批量数据
            index = np.squeeze(np.arange(0, RNASeq_train.shape[0]))
            fir_index = np.random.choice(index, size=RNASeq_train.shape[0], replace=False)

            RNASeq_train_tensor = torch.tensor(RNASeq_train, dtype=torch.float).to(device)
            miRNA_train_tensor = torch.tensor(miRNA_train, dtype=torch.float).to(device)

            ystatus_batch_train = ystatus_train[fir_index,]
            ystatus_train_tensor = torch.tensor(ystatus_batch_train, dtype=torch.float).to(device)
            ytime_batch_train = ytime_train[fir_index,]
            ytime_train_tensor = torch.tensor(ytime_batch_train, dtype=torch.float).to(device)
  
            real_batch_size = ystatus_train_tensor.shape[0]

            R_matrix_batch_train = build_risk_matrix_gpu(ytime_train_tensor)
            R_matrix_batch_train = R_matrix_batch_train.float()
          
            theta =  model.get_survival_result( RNASeq_train_tensor, miRNA_train_tensor, S_train )[fir_index,] 
            exp_theta = torch.reshape(torch.exp(theta), [real_batch_size])
            theta = torch.reshape(theta, [real_batch_size])
            loss = -torch.mean(torch.mul((theta - torch.log(torch.sum(torch.mul(exp_theta,
                                                                                     R_matrix_batch_train),
                                                                           dim=1))),
                                              torch.reshape(ystatus_train_tensor, [real_batch_size])))
            # 反向传播和优化
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adam_params, max_norm=1.0)
            optimizer.step()
          
            
            # ===== 3. 验证评估 =====
            model.eval()
            with torch.no_grad():
                weights = torch.softmax(torch.stack([model.gene_weight, model.mirna_weight]), dim=0)
                W_val = weights[0] * W_Gene_val + weights[1] * W_miRNA_val 
                S_val = model.get_normalized_graph(W_val)
                S_val = model.get_normalized_graph(W_val)

              
                real_batch_size = RNASeq_train_tensor.shape[0]    
                ytime_train_cpu = ytime_train_tensor.cpu().double().numpy()
                R_matrix_batch_train = build_risk_matrix_gpu(ytime_train_tensor)
                R_matrix_batch_train = R_matrix_batch_train.float()

                theta_train= model.get_survival_result( RNASeq_train_tensor, miRNA_train_tensor, S_train )
                exp_theta = torch.reshape(torch.exp(theta_train), [real_batch_size])
                theta_train = torch.reshape(theta_train, [real_batch_size])
            
                val_loss = -torch.mean(torch.mul((theta_train - torch.log(torch.sum(torch.mul(exp_theta,
                                                    R_matrix_batch_train), dim=1))),
                                                    torch.reshape(ystatus_train_tensor, [real_batch_size])))
                 # 训练集评估
                theta_train = model.get_survival_result( RNASeq_train_tensor, miRNA_train_tensor, S_train )
                theta_train_cpu = theta_train.detach().cpu().numpy()
                cind_train = CIndex(theta_train_cpu, ytime_train, ystatus_train)

                auc_train = AUC(theta_train_cpu, ytime_train, ystatus_train)
                # 验证集评估 - 关键修改：使用整个验证集
                theta_val = model.get_survival_result(RNASeq_val_tensor, miRNA_val_tensor, S_val)
                theta_val_cpu = theta_val.detach().cpu().numpy()
                cind_val = CIndex(theta_val_cpu, ytime_val, ystatus_val)
                auc_val = AUC(theta_val_cpu, ytime_val, ystatus_val)

            with open(f'Cox_Result_lr5e-05/Cox_Val/Regularizer_eval_randomseed{fold}_{timestamp}.log', 'a') as f:
                f.writelines(f'iter:{iter},val_loss:{val_loss.item():.6f},train_cind:{cind_train:.6f},val_cind:{cind_val:.6f},auc_val:{auc_val:.6f}\n')
            # 记录最佳验证C-index和AUC
            if  cind_train - cind_val > 0.05:
                if cind_val >= best_val_cindex:
                    best_val_cindex = cind_val
                    best_iter = iter
                if auc_val >= max_auc:
                    max_auc = auc_val
            # 学习率调度
            scheduler.step(cind_val)     
            
            # 打印训练信息
            print(f"训练轮次：{fold+1}/10 | 迭代：{iter}/100 | "
                  f"val_loss: {val_loss:.6f} | "
                 f"train C-index: {cind_train:.6f} |train AUC: {auc_train:.6f} | "
                  f"Val C-index: {cind_val:.6f} | Val AUC: {auc_val:.6f}")
            
          
        
        # 记录最佳性能
        max_cind_list.append(best_val_cindex)
        max_auc_list.append( max_auc)
        print(f"折 {fold+1} 最佳验证C-index: {best_val_cindex:.6f}, AUC: { max_auc:.6f}")
        with open(f'Cox_Result_lr5e-05/Cox_Val/Regularizer_eval_AVE_Cind_{timestamp}.log', 'a', encoding='utf-8') as f:
            f.writelines(str(best_iter) + ',' + str(best_val_cindex) +',' + 'max cind ave:'
                         + str(np.mean(np.array(max_cind_list))) 
                         +'±'+str(np.std(np.array(max_cind_list))) + '\n')
    # 最终结果汇总
    print(f"\n===== 交叉验证结果 =====")
    print(f"平均C-index: {np.mean(max_cind_list):.4f} ± {np.std(max_cind_list):.4f}")
    print(f"平均AUC: {np.mean(max_auc_list):.4f} ± {np.std(max_auc_list):.4f}")
    with open(f'Cox_Result_lr5e-05/Cox_Val/Regularizer_eval_AVE_Cind_{timestamp}.log', 'a', encoding='utf-8') as f:
        f.writelines("max cind ave:" + str(np.mean(np.array(max_cind_list)))+'±'+ str(np.std(np.array(max_cind_list))) + '\n')
        f.writelines("max auc ave:" + str(np.mean(np.array(max_auc_list)))+'±'+ str(np.std(np.array(max_auc_list))) + '\n')

      