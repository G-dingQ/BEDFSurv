import torch
import numpy as np
from cython_utils.metrics import cindex_cython

class ESOptimizer:
    def __init__(self, params, population_size=50, sigma=0.1, lr=0.1,  elite_ratio=0.2,device='cuda'):
        self.params = list(params)
        self.original_params = [p.detach().clone() for p in self.params]
        self.pop_size = population_size
        self.sigma = sigma
        self.lr = lr
        self.elite_ratio = elite_ratio  # 新增精英比例参数
        self.device = device
        self.best_fitness = -float('inf')
        self.noise_decay = 0.99
        
        # 预计算基础图结构的占位符
        self.W_Gene_base = None
        self.W_miRNA_base = None
    
    def set_base_graphs(self, W_Gene, W_miRNA):
        """设置预计算的基础图结构"""
        self.W_Gene_base = W_Gene.detach().clone().to(self.device)
        self.W_miRNA_base = W_miRNA.detach().clone().to(self.device)

    def compute_fusion_graph(self, gene_w, mirna_w):
        """
        使用预计算的基础图结构快速计算融合图
        """   
      
        weights = torch.softmax(torch.stack([gene_w, mirna_w]), dim=0)
        gene_weight = weights[0]
        mirna_weight = weights[1]
        
        # 计算加权融合图
        W = gene_weight * self.W_Gene_base + mirna_weight * self.W_miRNA_base   
        # 图归一化 (D^{-1/2} W D^{-1/2})
        D = W.sum(1)
        D_inv_sqrt = torch.sqrt(1.0 / (D + 1e-6))
        return D_inv_sqrt * W * D_inv_sqrt
    
    def evaluate(self, model, RNASeq, miRNA,   y_time, y_status):
        """
        使用给定权重评估模型
        """
        with torch.no_grad():
          
            S = self.compute_fusion_graph(model.gene_weight, model.mirna_weight)
           # 前向传播

            pred = model(RNASeq, miRNA, S)
            
            # 计算C-index
            pred_np = np.ascontiguousarray(pred.cpu().ravel(), dtype=np.float64)
            ytime_np = np.ascontiguousarray(y_time, dtype=np.float64)
            ystatus_np = np.ascontiguousarray(y_status, dtype=np.int32)
            c_index = cindex_cython(pred_np, ytime_np, ystatus_np)
            return c_index

    def step(self, model, RNASeq, miRNA, y_time, y_status):
        # 确保基础图已设置
        if self.W_Gene_base is None or self.W_miRNA_base is None:
            raise RuntimeError("Base graphs not set. Call set_base_graphs() first.")
        
        population = []
        noise_list = []
        
        # 保存当前参数状态
        current_params = [p.detach().clone() for p in self.params]
        
        # 1. 生成扰动种群并评估
        for i in range(self.pop_size):
            # 生成随机噪声
            noise = [torch.randn_like(p) * self.sigma for p in self.original_params]
            
            # 创建扰动参数
            perturbed_params = [
                p + n for p, n in zip(self.original_params, noise)
            ]
            
            # 临时应用扰动参数到模型
            for p, new_p in zip(self.params, perturbed_params):
                p.data.copy_(new_p.data)
            
            # 评估当前扰动权重
            fitness = self.evaluate(
                model, 
                RNASeq, 
                miRNA,
              
                y_time, 
                y_status
            )
            
            population.append(fitness)
            noise_list.append(noise)
            
            # 恢复原始参数
            for p, orig_p in zip(self.params, current_params):
                p.data.copy_(orig_p.data)
        
        # 2. 选择精英个体
        population = np.array(population)
        elite_size = max(1, int(self.pop_size * self.elite_ratio))
        elite_indices = np.argsort(population)[-elite_size:]
        elite_fitness = population[elite_indices]
        elite_noise = [noise_list[i] for i in elite_indices]
        
        # 3. 使用排名权重计算梯度
        ranks = np.arange(elite_size) + 1
        weights = ranks / np.sum(ranks)
        weights_tensor = torch.tensor(weights, device=self.device, dtype=torch.float32)
        
        # 4. 更新原始参数
        with torch.no_grad():
            for param_idx, param in enumerate(self.params):
                # 堆叠精英噪声
                noise_stack = torch.stack([n[param_idx] for n in elite_noise])
                
                # 计算梯度
                grad = (weights_tensor @ noise_stack.view(elite_size, -1)).view_as(param)
                grad /= (elite_size * self.sigma)
                
                # 应用更新
                param.data.add_(self.lr * grad)
                self.original_params[param_idx] = param.detach().clone()
        
        # 5. 动态调整超参数
        best_fitness = np.max(population)
        if best_fitness > self.best_fitness:
            self.best_fitness = best_fitness
            self.sigma *= 0.995  # 找到更好解时缓慢减小噪声
            self.lr *= 0.998    # 轻微降低学习率
        else:
            self.sigma *= 0.98   # 未改善时快速减小噪声
            self.lr *= 0.995    # 适度降低学习率
        
        # 保持最小阈值
        self.sigma = max(self.sigma, 0.01)
        self.lr = max(self.lr, 1e-4)
        
        return best_fitness
   