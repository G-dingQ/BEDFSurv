import optuna
from optuna.trial import TrialState
import pandas as pd
import numpy as np
import torch
print(torch.__version__)
import random
import math
import os
import time
from neural_network import Graph_Survival_Analysis
from es_optimizer import ESOptimizer
from sklearn.model_selection import StratifiedKFold
import torch.nn as nn
from cython_utils.metrics import cindex_cython
from cython_utils.auc_utils import compute_auc
import hashlib

# 确保确定性计算
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.set_float32_matmul_precision('high')
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

def build_risk_matrix_gpu(ytime_tensor):
    """GPU上构建风险矩阵，完全匹配主脚本实现"""
    if not isinstance(ytime_tensor, torch.Tensor):
        ytime_tensor = torch.tensor(ytime_tensor, dtype=torch.float64, device='cuda')
    else:
        ytime_tensor = ytime_tensor.to(dtype=torch.float64, device='cuda')
    
    ytime = ytime_tensor.flatten()
    n = ytime.shape[0]
    ytime_row = ytime.unsqueeze(0)
    ytime_col = ytime.unsqueeze(1)
    R = (ytime_row >= ytime_col).to(torch.int32)
    return R

def set_seed(seed):
    """设置随机种子，完全匹配主脚本实现"""
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def CIndex(pred, ytime_test, ystatus_test):
    pred = np.ascontiguousarray(pred.ravel(), dtype=np.float64)
    ytime = np.ascontiguousarray(ytime_test, dtype=np.float64)
    ystatus = np.ascontiguousarray(ystatus_test, dtype=np.int32)
    return cindex_cython(pred, ytime, ystatus)

def AUC(pred, ytime_test, ystatus_test):
    pred = np.squeeze(pred).astype(np.float64)
    ytime = ytime_test.astype(np.float64)
    ystatus = ystatus_test.astype(np.int32)
    return compute_auc(pred, ytime, ystatus)

class TuneGraphSurvival(Graph_Survival_Analysis):
    """可调优模型，包含头数自动修正逻辑"""
    def __init__(self, params, RNASeq_dim, miRNA_dim, device='cuda'):
        # 头数自动修正
        dim = params['dim']
        FIXED_HEAD_CANDIDATES = [4, 5, 8, 10, 16, 20, 25, 32]
        
        # 修正所有头数
        for head_type in ['RNASeq_num_heads', 'miRNA_num_heads', 'caf_num_heads']:
            num_heads = params[head_type]
            if dim % num_heads != 0:
                valid_heads = [h for h in FIXED_HEAD_CANDIDATES if dim % h == 0]
                if valid_heads:
                    # 找到最接近的有效头数
                    closest = min(valid_heads, key=lambda x: abs(x - num_heads))
                    params[head_type] = closest
                    print(f"修正 {head_type}: {num_heads} -> {closest} (dim={dim})")
                else:
                    params[head_type] = 1
                    print(f"强制修正 {head_type}: {num_heads} -> 1 (dim={dim})")
        
        super().__init__(
            RNASeq_dim=RNASeq_dim,
            miRNA_dim=miRNA_dim,
            dim=dim,
            device=device,
            k=params['k'],
            train_scale_factor=params['train_scale_factor'],
            val_scale_factor=params['val_scale_factor'],
            rnaseq_num_heads=params['RNASeq_num_heads'],
            mirna_num_heads=params['miRNA_num_heads'],
            caf_num_heads=params['caf_num_heads'],
            RNASeq_reduction=params['RNASeq_reduction'],
            miRNA_reduction=params['miRNA_reduction']
        )
        # 保存实际使用的头数
        self.actual_rnaseq_heads = params['RNASeq_num_heads']
        self.actual_mirna_heads = params['miRNA_num_heads']
        self.actual_caf_heads = params['caf_num_heads']

def objective(trial):
    # 固定全局随机种子
    set_seed(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # ==================== 超参数采样 ====================
    params = {
        # Adam优化器参数
        'RNASeq_lr': trial.suggest_float('RNASeq_lr', 1e-6, 5e-3, log=True),
        'miRNA_lr': trial.suggest_float('miRNA_lr', 1e-6, 5e-3, log=True),
        'caf_lr': trial.suggest_float('caf_lr', 1e-6, 5e-3, log=True),
        'GCN_lr': trial.suggest_float('GCN_lr', 1e-6, 5e-3, log=True),
        'weight_decay': trial.suggest_float('weight_decay', 3e-6, 1e-2, log=True),
        
        # ES优化器参数
        'population_size': trial.suggest_int('population_size', 30, 100),
        'sigma': trial.suggest_float('sigma', 0.1, 0.4),
        'es_lr': trial.suggest_float('es_lr', 0.1, 0.4),
        'elite_ratio': trial.suggest_float('elite_ratio', 0.05, 0.3),
        
        # 模型结构参数
        'dim': trial.suggest_categorical('dim', [50, 100, 128, 150]), 
        'RNASeq_reduction': trial.suggest_int('RNASeq_reduction', 4, 16),
        'miRNA_reduction': trial.suggest_int('miRNA_reduction', 2, 8),
        'k': trial.suggest_int('k', 5, 15),
        'train_scale_factor': trial.suggest_float('train_scale_factor', 0.1, 0.4),
        'val_scale_factor': trial.suggest_float('val_scale_factor', 0.1, 0.4),
        
        # 注意力头数（自动修正）
        'RNASeq_num_heads': trial.suggest_categorical('RNASeq_num_heads', [ 4, 5, 8, 10, 16, 20, 25, 32]),
        'miRNA_num_heads': trial.suggest_categorical('miRNA_num_heads', [ 4, 5, 8, 10, 16, 20, 25, 32]),
        'caf_num_heads': trial.suggest_categorical('caf_num_heads', [ 4, 5, 8, 10, 16, 20, 25, 32]),
    }
    
    # ==================== 数据准备 ====================
    data_base_path = "E:/SurvivalPrediction/Data_preprocessing/matched_RNASeq_miRNA_clinical/OV"
    clinical_dataframe = pd.read_csv(data_base_path + "/clinical.csv")
    RNASeq_dataframe = pd.read_csv(data_base_path + "/RNASeq.csv")
    miRNA_dataframe = pd.read_csv(data_base_path + "/miRNA.csv")
    
    RNASeq_feature = np.array(RNASeq_dataframe)
    miRNA_feature = np.array(miRNA_dataframe)
    clinical_feature = np.array(clinical_dataframe)
    
    ystatus = np.squeeze(clinical_feature[:, 0])
    ytime = np.squeeze(clinical_feature[:, 1])
      
    # ==================== 10折交叉验证 ====================
    max_cind_list = []
    max_auc_list = []
    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=3407)
    
    for fold, (train_index, val_index) in enumerate(skf.split(np.arange(len(ystatus)), ystatus)):
        print(f"\n===== Fold {fold+1}/{n_splits} =====")
        # 每折使用不同的随机种子
        set_seed(3407 + fold)
        
        # 数据划分（完全匹配主脚本）
        RNASeq_train, RNASeq_val = RNASeq_feature[train_index], RNASeq_feature[val_index]
        miRNA_train, miRNA_val = miRNA_feature[train_index], miRNA_feature[val_index]
        ystatus_train, ystatus_val = ystatus[train_index], ystatus[val_index]
        ytime_train, ytime_val = ytime[train_index], ytime[val_index]
        
        # 转换为Tensor
        RNASeq_train_tensor = torch.tensor(RNASeq_train, dtype=torch.float).to(device)
        miRNA_train_tensor = torch.tensor(miRNA_train, dtype=torch.float).to(device)
        RNASeq_val_tensor = torch.tensor(RNASeq_val, dtype=torch.float).to(device)
        miRNA_val_tensor = torch.tensor(miRNA_val, dtype=torch.float).to(device)
        
        # 初始化模型
        model = TuneGraphSurvival(
            params,
            RNASeq_dim=RNASeq_dataframe.shape[1],
            miRNA_dim=miRNA_dataframe.shape[1],
            device=device
        ).to(device)
        
        # 分离参数
        es_params = model.get_es_params()
        adam_params = model.get_adam_params()
        
        # 预计算图结构（完全匹配主脚本）
        with torch.no_grad():
            W_Gene_train = model.build_graph(RNASeq_train_tensor, is_train=True)
            W_miRNA_train = model.build_graph(miRNA_train_tensor, is_train=True)
            weights = torch.softmax(torch.stack([model.gene_weight, model.mirna_weight]), dim=0)
            W_train = weights[0] * W_Gene_train + weights[1] * W_miRNA_train
            S_train = model.get_normalized_graph(W_train)
            W_Gene_val = model.build_graph(RNASeq_val_tensor, is_train=False)
            W_miRNA_val = model.build_graph(miRNA_val_tensor, is_train=False)
        
        # 初始化优化器（完全匹配主脚本）
        es_optimizer = ESOptimizer(
            params=es_params,
            population_size=params['population_size'],
            sigma=params['sigma'],
            lr=params['es_lr'],
            elite_ratio=params['elite_ratio'],
            device=device,
        )
        es_optimizer.set_base_graphs(W_Gene_train, W_miRNA_train)
        
        optimizer = torch.optim.Adam([
            {'params': model.RNASeq_encoding.parameters(), 'lr': params['RNASeq_lr']},
            {'params': model.miRNA_encoding.parameters(), 'lr': params['miRNA_lr']},
            {'params': model.caf.parameters(), 'lr': params['caf_lr']},
            {'params': model.GCN_feature_fusion.parameters(), 'lr': params['GCN_lr']},
        ], weight_decay=params['weight_decay'])
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 
            mode='max', 
            factor=0.7,
            patience=5,
            threshold=0.001
        )
        
        # ==================== 训练循环 ====================
        best_val_cindex = 0
        max_auc = 0
        best_iter = 0
        
        for iter in range(1, 101):
            model.train()
            
            # 1. ES优化（完全匹配主脚本）
            current_fitness = es_optimizer.step(
                model, 
                RNASeq_train_tensor, 
                miRNA_train_tensor, 
                ytime_train, 
                ystatus_train
            )
            
            # 2. Adam优化（完全匹配主脚本）
            optimizer.zero_grad()
            with torch.no_grad():
                weights = torch.softmax(torch.stack([model.gene_weight, model.mirna_weight]), dim=0)
                W_train = weights[0] * W_Gene_train + weights[1] * W_miRNA_train
                S_train = model.get_normalized_graph(W_train)
            
            # 准备批量数据（完全匹配主脚本）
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
            loss = -torch.mean(torch.mul((theta - torch.log( 
                torch.sum(torch.mul(exp_theta, R_matrix_batch_train),dim=1))),
                torch.reshape(ystatus_train_tensor, [real_batch_size])))
            # 反向传播和优化
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adam_params, max_norm=1.0)
            optimizer.step()
          
            
            # ==================== 验证评估 ====================
            model.eval()
            with torch.no_grad():
                weights = torch.softmax(torch.stack([model.gene_weight, model.mirna_weight]), dim=0)
                W_val = weights[0] * W_Gene_val + weights[1] * W_miRNA_val 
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
                theta_train_cpu = theta_train.detach().cpu().numpy()
                cind_train = CIndex(theta_train_cpu, ytime_train, ystatus_train)
                auc_train = AUC(theta_train_cpu, ytime_train, ystatus_train)
                
                # 验证集评估
                theta_val = model.get_survival_result(RNASeq_val_tensor, miRNA_val_tensor, S_val)
                theta_val_cpu = theta_val.detach().cpu().numpy()
                cind_val = CIndex(theta_val_cpu, ytime_val, ystatus_val)
                auc_val = AUC(theta_val_cpu, ytime_val, ystatus_val)
            
            # 记录最佳验证C-index和AUC（完全匹配主脚本逻辑）
            if cind_train - cind_val > 0.05:
                if cind_val >= best_val_cindex:
                    best_val_cindex = cind_val
                    best_iter = iter
                if auc_val >= max_auc:
                    max_auc = auc_val
            
            # 学习率调度
            scheduler.step(cind_val)
            
            # 打印训练信息（匹配主脚本格式）
            print(f"训练轮次：{fold+1}/10 | 迭代：{iter}/100 | "
                  f"val_loss: {val_loss:.6f} | "
                  f"train C-index: {cind_train:.6f} |train AUC: {auc_train:.6f} | "
                  f"Val C-index: {cind_val:.6f} | Val AUC: {auc_val:.6f}")
        # 记录最佳性能
        max_cind_list.append(best_val_cindex)
        max_auc_list.append(max_auc)
        print(f"折 {fold+1} 最佳验证C-index: {best_val_cindex:.6f}, AUC: {max_auc:.6f}")
    
    # 计算平均性能
    avg_cindex = np.mean(max_cind_list)
    avg_auc = np.mean(max_auc_list)
    
    # 保存详细结果到试验属性
    trial.set_user_attr("max_cind_list", max_cind_list)
    trial.set_user_attr("max_auc_list", max_auc_list)
    trial.set_user_attr("actual_rnaseq_heads", model.actual_rnaseq_heads)
    trial.set_user_attr("actual_mirna_heads", model.actual_mirna_heads)
    
    return avg_cindex



def main():
    storage_url = "sqlite:///survival_study.db"
    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=1),
        storage=storage_url,
        study_name="survival_study",
        load_if_exists=True
    )
    
    # 最佳结果追踪
    best_avg_cindex = 0
    
    def save_best_result(trial, avg_cindex):
        """保存最佳结果到日志文件"""
        with open('Cox_Result_lr5e-05/Cox_Val/optuna_cindx.log', 'w', encoding='utf-8') as f:
            f.write(f"===== Best Trial Information =====\n")
            f.write(f"Trial Number: {trial.number}\n")
            f.write(f"Average C-index: {avg_cindex:.6f}\n")
            f.write("\nParameters:\n")
            for key, value in trial.params.items():
                f.write(f"{key}: {value}\n")
            
            f.write("\nActual Heads (after adjustment):\n")
            f.write(f"RNASeq_num_heads: {trial.user_attrs['actual_rnaseq_heads']}\n")
            f.write(f"miRNA_num_heads: {trial.user_attrs['actual_mirna_heads']}\n")
            
            f.write("\nAdditional Attributes:\n")
            f.write(f"Fold-wise C-indices: {trial.user_attrs['max_cind_list']}\n")
            f.write(f"Fold-wise AUC: {trial.user_attrs['max_auc_list']}\n")
            f.write("================================\n")
    
    def log_trial_callback(study, trial):
        """回调函数，用于实时更新最佳结果"""
        nonlocal best_avg_cindex
        if trial.value is not None: 
            current_avg_cindex = trial.value
            if current_avg_cindex > best_avg_cindex:
                best_avg_cindex = current_avg_cindex
                save_best_result(trial, current_avg_cindex)
                print(f"\nNew best result found! Average C-index: {current_avg_cindex:.6f}")
                print("Results saved to log file.")
    
    try:
        study.optimize(
            objective, 
            n_trials=12000, 
            timeout=3600*88000,
            callbacks=[log_trial_callback],
            show_progress_bar=True
        )
    except KeyboardInterrupt:
        print("Optimization stopped by user.")
    
    # 输出最佳试验结果
    print("\n===== Best trial =====")
    trial = study.best_trial
    print(f"Value (Average C-index): {trial.value:.4f}")
    
    print("Params:")
    for key, value in trial.params.items():
        print(f"  {key}: {value}")
    
    # 保存最佳参数
    best_params = trial.params
    pd.DataFrame([best_params]).to_csv("best_params.csv", index=False)
    
    # 可视化
    try:
        fig = optuna.visualization.plot_optimization_history(study)
        fig.write_image("optimization_history.png")
        
        fig = optuna.visualization.plot_param_importances(study)
        fig.write_image("param_importances.png")
    except Exception as e:
        print(f"Visualization error: {e}")
    
    print("Optimization completed.")

if __name__ == '__main__':
    main()
