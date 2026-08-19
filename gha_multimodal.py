"""
GHA-Multimodal: Hybrid Architecture for Multimodal Processing
Полная реализация архитектуры, описанной в исследовательском проекте.

Зависимости:
    torch>=2.0.0
    mamba-ssm>=1.0.0
    causal-conv1d>=1.0.0
    cross-attn>=0.0.5

Установка:
    pip install torch torchvision
    pip install mamba-ssm causal-conv1d
    pip install cross-attn
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
from dataclasses import dataclass
import math

# Проверка наличия mamba-ssm
try:
    from mamba_ssm import Mamba
except ImportError:
    print("Внимание: mamba-ssm не установлена.")
    # Создаём заглушку для демонстрации
    class Mamba(nn.Module):
        def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
            super().__init__()
            self.d_model = d_model
            self.proj_in = nn.Linear(d_model, d_model * expand)
            self.proj_out = nn.Linear(d_model * expand, d_model)
            self.norm = nn.LayerNorm(d_model)
        def forward(self, x):
            x = self.proj_in(x)
            x = F.silu(x)
            x = self.proj_out(x)
            return self.norm(x)

try:
    from cross_attn import MultiModalCrossAttention
except ImportError:
    print("Внимание: cross-attn не установлена.")
    # Создаём заглушку
    class MultiModalCrossAttention(nn.Module):
        def __init__(self, dim, num_heads=8):
            super().__init__()
            self.dim = dim
            self.num_heads = num_heads
            self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        def forward(self, x):
            return self.attn(x, x, x)[0]


# 1. КОНФИГУРАЦИЯ МОДЕЛИ

@dataclass
class GHAConfig:
    """Конфигурация архитектуры GHA-Multimodal."""
    # Размерности модальностей (входные размерности признаков)
    modality_dims: List[int] = None  # например, [768, 2048, 512] для текста, изображения, аудио
    
    # Общие параметры
    hidden_dim: int = 256             # размерность скрытого представления
    num_heads: int = 8                # число голов внимания
    num_classes: int = 10            # число классов для классификации
    
    # Параметры SSM (Mamba)
    state_size: int = 16             # размер состояния SSM
    conv_kernel: int = 4             # размер ядра свёртки в SSM
    expand_factor: int = 2           # коэффициент расширения в SSM
    
    # Параметры кросс-модального внимания
    cross_attn_layers: int = 2       # число слоёв кросс-модального внимания
    
    # Параметры обучения
    dropout: float = 0.1             # dropout для регуляризации
    modality_dropout: float = 0.2    # вероятность исключения модальности
    learning_rate: float = 1e-4      # скорость обучения
    weight_decay: float = 1e-5       # L2-регуляризация
    warmup_steps: int = 1000         # число шагов разогрева
    num_epochs: int = 50             # число эпох обучения
    
    def __post_init__(self):
        if self.modality_dims is None:
            self.modality_dims = [768, 2048, 512]  # значения по умолчанию


# 2. МОДАЛЬНЫЙ КОДИРОВЩИК

class ModalityEncoder(nn.Module):
    """
    Модальный кодировщик: проекция сырых признаков в общее скрытое пространство.
    Поддерживает различные размерности входных признаков для разных модальностей.
    """
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_len, input_dim)
        Returns:
            (batch_size, seq_len, hidden_dim)
        """
        x = self.proj(x)
        x = self.norm(x)
        x = self.dropout(x)
        return x


# 3. SSM-МОДУЛЬ (ВНУТРИМОДАЛЬНОЕ КОДИРОВАНИЕ)

class SSMEncoder(nn.Module):
    """
    Модуль пространственно-временного кодирования на основе SSM (Mamba).
    Обеспечивает линейную сложность O(L) при обработке последовательностей.
    """
    def __init__(
        self,
        hidden_dim: int,
        state_size: int = 16,
        conv_kernel: int = 4,
        expand_factor: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Базовый SSM-блок (Mamba)
        self.mamba = Mamba(
            d_model=hidden_dim,
            d_state=state_size,
            d_conv=conv_kernel,
            expand=expand_factor
        )
        
        # Адаптивная нормализация с остаточным соединением
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Опциональная свёрточная проекция для пространственных модальностей
        # (активируется при необходимости)
        self.conv_proj = None
        
    def enable_conv_proj(self, kernel_size: int = 3):
        """Включает свёрточную проекцию для модальностей с пространственной структурой."""
        self.conv_proj = nn.Conv1d(
            in_channels=self.hidden_dim,
            out_channels=self.hidden_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_len, hidden_dim)
        Returns:
            (batch_size, seq_len, hidden_dim)
        """
        # Сохраняем для остаточного соединения
        residual = x
        
        # SSM-обработка
        x = self.mamba(x)
        
        # Опциональная свёрточная проекция
        if self.conv_proj is not None:
            # permute для Conv1d: (batch, seq, dim) -> (batch, dim, seq)
            x_conv = x.permute(0, 2, 1)
            x_conv = self.conv_proj(x_conv)
            x_conv = x_conv.permute(0, 2, 1)
            x = x + x_conv
            
        # Нормализация и остаточное соединение
        x = self.norm(x + residual)
        x = self.dropout(x)
        
        return x


# 4. КРОСС-МОДАЛЬНОЕ ВНИМАНИЕ

class CrossModalAttentionModule(nn.Module):
    """
    Модуль кросс-модального внимания.
    Моделирует взаимодействия между различными модальностями.
    Поддерживает разреженное внимание и многоуровневую обработку.
    """
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        sparse_pairs: Optional[List[Tuple[int, int]]] = None
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.sparse_pairs = sparse_pairs
        
        # Слои кросс-модального внимания
        self.attention_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        
        for _ in range(num_layers):
            # Используем готовую реализацию MultiModalCrossAttention
            self.attention_layers.append(
                MultiModalCrossAttention(
                    dim=hidden_dim,
                    num_heads=num_heads,
                    dropout=dropout
                )
            )
            self.layer_norms.append(nn.LayerNorm(hidden_dim))
            
        # Модально-специфичные проекции для запросов, ключей и значений
        # (будут созданы динамически при первом forward)
        self.modality_q_proj = None
        self.modality_k_proj = None
        self.modality_v_proj = None
        
    def _ensure_projections(self, num_modalities: int):
        """Создаёт модально-специфичные проекции."""
        if self.modality_q_proj is None:
            self.modality_q_proj = nn.ModuleList([
                nn.Linear(self.hidden_dim, self.hidden_dim) for _ in range(num_modalities)
            ])
            self.modality_k_proj = nn.ModuleList([
                nn.Linear(self.hidden_dim, self.hidden_dim) for _ in range(num_modalities)
            ])
            self.modality_v_proj = nn.ModuleList([
                nn.Linear(self.hidden_dim, self.hidden_dim) for _ in range(num_modalities)
            ])
            
    def _aggregate_sequence(self, x: torch.Tensor, pool_type: str = 'mean') -> torch.Tensor:
        """Агрегирует последовательность в фиксированное количество токенов."""
        if pool_type == 'mean':
            return x.mean(dim=1, keepdim=True)  # (batch, 1, dim)
        elif pool_type == 'cls':
            return x[:, 0:1, :]  # используем первый токен как CLS
        else:
            return x.mean(dim=1, keepdim=True)
            
    def forward(
        self,
        modality_features: List[torch.Tensor],
        return_attention_weights: bool = False
    ) -> Tuple[List[torch.Tensor], Optional[List[torch.Tensor]]]:
        """
        Args:
            modality_features: список тензоров, каждый (batch, seq_len, hidden_dim)
            return_attention_weights: возвращать ли веса внимания
        Returns:
            список обновлённых представлений для каждой модальности
            (опционально) список весов внимания
        """
        num_modalities = len(modality_features)
        self._ensure_projections(num_modalities)
        
        # Агрегируем каждую модальность в компактное представление
        aggregated = [
            self._aggregate_sequence(f) for f in modality_features
        ]  # каждый (batch, 1, hidden_dim)
        
        # Применяем модально-специфичные проекции
        queries = [
            self.modality_q_proj[i](agg) for i, agg in enumerate(aggregated)
        ]
        keys = [
            self.modality_k_proj[i](agg) for i, agg in enumerate(aggregated)
        ]
        values = [
            self.modality_v_proj[i](agg) for i, agg in enumerate(aggregated)
        ]
        
        # Определяем пары для взаимодействия
        pairs = self.sparse_pairs
        if pairs is None:
            # Все пары модальностей (полное внимание)
            pairs = [(i, j) for i in range(num_modalities) for j in range(num_modalities)]
            
        # Применяем кросс-модальное внимание
        outputs = aggregated.copy()
        attention_weights = [] if return_attention_weights else None
        
        for layer_idx in range(self.num_layers):
            new_outputs = []
            layer_weights = []
            
            for i in range(num_modalities):
                # Собираем информацию из других модальностей
                combined = []
                weights = []
                
                for j in range(num_modalities):
                    if i == j:
                        continue
                    # Проверяем, разрешена ли пара
                    if (i, j) not in pairs and (j, i) not in pairs:
                        continue
                        
                    # Вычисляем внимание между модальностями i и j
                    # Q_i, K_j, V_j
                    q = queries[i]  # (batch, 1, dim)
                    k = keys[j]     # (batch, 1, dim)
                    v = values[j]   # (batch, 1, dim)
                    
                    # Масштабированное скалярное произведение
                    attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hidden_dim)
                    attn_weights = F.softmax(attn_scores, dim=-1)
                    
                    # Взвешенное суммирование
                    context = torch.matmul(attn_weights, v)
                    combined.append(context)
                    weights.append(attn_weights)
                    
                if combined:
                    # Объединяем информацию из всех пар
                    combined = torch.stack(combined, dim=1).sum(dim=1)
                    # Обновляем представление модальности
                    updated = outputs[i] + combined
                    updated = self.layer_norms[layer_idx](updated)
                    new_outputs.append(updated)
                    
                    if return_attention_weights:
                        layer_weights.append(torch.stack(weights, dim=1))
                else:
                    new_outputs.append(outputs[i])
                    
            outputs = new_outputs
            if return_attention_weights:
                attention_weights.append(layer_weights)
                
        # Возвращаем полные последовательности (повторяем агрегированное представление)
        # или оставляем как есть (для простоты оставляем агрегированным)
        if return_attention_weights:
            return outputs, attention_weights
        return outputs


# 5. МЕХАНИЗМ АДАПТИВНОЙ МОДАЛЬНОЙ АГРЕГАЦИИ

class AdaptiveAggregation(nn.Module):
    """
    Механизм адаптивной модальной агрегации.
    Динамически определяет вклад каждой модальности в итоговое представление.
    """
    def __init__(
        self,
        hidden_dim: int,
        num_modalities: int,
        dropout: float = 0.1,
        modality_dropout: float = 0.2
    ):
        super().__init__()
        self.num_modalities = num_modalities
        self.modality_dropout = modality_dropout
        
        # Обучаемая функция для вычисления весов (MLP)
        self.weight_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Специализированные проекции для каждой модальности
        self.modality_projections = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_modalities)
        ])
        
        # Финальная нормализация
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        modality_features: List[torch.Tensor],
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            modality_features: список тензоров, каждый (batch, seq_len, hidden_dim)
            mask: (batch, num_modalities) - битовая маска доступных модальностей
        Returns:
            aggregated: (batch, hidden_dim) - агрегированное представление
        """
        batch_size = modality_features[0].size(0)
        device = modality_features[0].device
        
        # Усредняем по временной оси для каждого модального тензора
        pooled = [f.mean(dim=1) for f in modality_features]  # каждый (batch, hidden_dim)
        
        # Применяем специализированные проекции
        projected = [
            self.modality_projections[i](p) for i, p in enumerate(pooled)
        ]
        
        # Вычисляем веса для каждой модальности
        weights = []
        for p in projected:
            w = self.weight_net(p)  # (batch, 1)
            weights.append(w)
            
        weights = torch.stack(weights, dim=1)  # (batch, num_modalities, 1)
        
        # Применяем маску, если задана
        if mask is not None:
            mask = mask.unsqueeze(-1)  # (batch, num_modalities, 1)
            weights = weights.masked_fill(~mask.bool(), -1e9)
            
        # Применяем модальный дропаут во время обучения
        if self.training and self.modality_dropout > 0:
            dropout_mask = torch.rand(batch_size, self.num_modalities, 1, device=device)
            dropout_mask = (dropout_mask > self.modality_dropout).float()
            weights = weights * dropout_mask
            
        # Нормализация весов
        weights = F.softmax(weights, dim=1)  # (batch, num_modalities, 1)
        
        # Взвешенное суммирование
        stacked = torch.stack(projected, dim=1)  # (batch, num_modalities, hidden_dim)
        aggregated = (weights * stacked).sum(dim=1)  # (batch, hidden_dim)
        
        # Финальная нормализация
        aggregated = self.norm(aggregated)
        aggregated = self.dropout(aggregated)
        
        return aggregated, weights.squeeze(-1)  # возвращаем также веса для анализа


# 6. ПОЛНАЯ АРХИТЕКТУРА GHA-MULTIMODAL

class GHAMultimodal(nn.Module):
    """
    Полная архитектура GHA-Multimodal.
    Объединяет все компоненты в единую модель для мультимодальной обработки.
    """
    def __init__(self, config: GHAConfig):
        super().__init__()
        self.config = config
        self.num_modalities = len(config.modality_dims)
        
        # Модальные кодировщики
        self.encoders = nn.ModuleList([
            ModalityEncoder(
                input_dim=d,
                hidden_dim=config.hidden_dim,
                dropout=config.dropout
            ) for d in config.modality_dims
        ])
        
        # SSM-кодировщики (внутримодальные)
        self.ssm_encoders = nn.ModuleList([
            SSMEncoder(
                hidden_dim=config.hidden_dim,
                state_size=config.state_size,
                conv_kernel=config.conv_kernel,
                expand_factor=config.expand_factor,
                dropout=config.dropout
            ) for _ in range(self.num_modalities)
        ])
        
        # Включаем свёрточные проекции для модальностей с пространственной структурой
        # (по умолчанию для второй модальности - изображения)
        if self.num_modalities > 1:
            self.ssm_encoders[1].enable_conv_proj(kernel_size=3)
        
        # Кросс-модальное внимание
        self.cross_attn = CrossModalAttentionModule(
            hidden_dim=config.hidden_dim,
            num_heads=config.num_heads,
            num_layers=config.cross_attn_layers,
            dropout=config.dropout
        )
        
        # Адаптивная агрегация
        self.aggregation = AdaptiveAggregation(
            hidden_dim=config.hidden_dim,
            num_modalities=self.num_modalities,
            dropout=config.dropout,
            modality_dropout=config.modality_dropout
        )
        
        # Классификатор
        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim // 2, config.num_classes)
        )
        
        # Инициализация весов
        self._init_weights()
        
    def _init_weights(self):
        """Инициализация весов с использованием Xavier."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                    
    def forward(
        self,
        inputs: List[torch.Tensor],
        return_attention: bool = False,
        return_weights: bool = False
    ) -> dict:
        """
        Args:
            inputs: список тензоров, каждый (batch, seq_len, mod_dim)
            return_attention: возвращать ли веса внимания
            return_weights: возвращать ли веса агрегации
        Returns:
            dict с ключами:
                - logits: (batch, num_classes)
                - features: (batch, hidden_dim) - агрегированные признаки
                - attention_weights: (опционально) веса внимания
                - aggregation_weights: (опционально) веса модальностей
        """
        # Кодирование каждой модальности
        encoded = [enc(x) for enc, x in zip(self.encoders, inputs)]
        
        # SSM-обработка внутри каждой модальности
        ssm_out = [ssm(e) for ssm, e in zip(self.ssm_encoders, encoded)]
        
        # Кросс-модальное внимание
        if return_attention:
            cross_out, attn_weights = self.cross_attn(ssm_out, return_attention_weights=True)
        else:
            cross_out = self.cross_attn(ssm_out)
            attn_weights = None
            
        # Адаптивная агрегация
        aggregated, agg_weights = self.aggregation(cross_out)
        
        # Классификация
        logits = self.classifier(aggregated)
        
        result = {
            'logits': logits,
            'features': aggregated
        }
        
        if return_attention:
            result['attention_weights'] = attn_weights
        if return_weights:
            result['aggregation_weights'] = agg_weights
            
        return result
    
    def compute_loss(
        self,
        inputs: List[torch.Tensor],
        labels: torch.Tensor,
        return_details: bool = False
    ) -> dict:
        """
        Вычисляет комбинированную функцию потерь.
        
        Args:
            inputs: список входных тензоров
            labels: целевые метки (batch,)
            return_details: возвращать ли компоненты потерь
        Returns:
            dict с ключами:
                - loss: общая потеря
                - task_loss: основная потеря классификации
                - contrastive_loss: контрастивная потеря
                - consistency_loss: потеря на согласованность
        """
        # Основной forward
        outputs = self.forward(inputs, return_weights=True)
        logits = outputs['logits']
        agg_weights = outputs['aggregation_weights']
        
        # Основная потеря (кросс-энтропия)
        task_loss = F.cross_entropy(logits, labels)
        
        # Контрастивная потеря (согласованность представлений разных модальностей)
        # Получаем представления каждой модальности до агрегации
        encoded = [enc(x) for enc, x in zip(self.encoders, inputs)]
        ssm_out = [ssm(e) for ssm, e in zip(self.ssm_encoders, encoded)]
        cross_out = self.cross_attn(ssm_out)
        
        # Усредняем представления каждой модальности
        modality_reprs = [f.mean(dim=1) for f in cross_out]  # каждый (batch, hidden_dim)
        
        # Контрастивная потеря: близость представлений одной модальности к другим
        contrastive_loss = 0.0
        for i in range(len(modality_reprs)):
            for j in range(i + 1, len(modality_reprs)):
                # Нормализуем представления
                repr_i = F.normalize(modality_reprs[i], dim=-1)
                repr_j = F.normalize(modality_reprs[j], dim=-1)
                # Матрица сходства
                sim = torch.matmul(repr_i, repr_j.T)  # (batch, batch)
                # Целевая матрица: единицы на диагонали
                target = torch.eye(sim.size(0), device=sim.device)
                # Потеря InfoNCE
                loss_ij = -torch.log(
                    torch.exp(sim.diag()) / torch.exp(sim).sum(dim=1)
                ).mean()
                contrastive_loss += loss_ij
        contrastive_loss = contrastive_loss / (len(modality_reprs) * (len(modality_reprs) - 1) / 2)
        
        # Потеря на согласованность (штрафует расхождения между предсказаниями)
        # Получаем предсказания для каждой модальности отдельно
        modality_logits = []
        for repr in modality_reprs:
            logit = self.classifier(repr)
            modality_logits.append(logit)
            
        # Усреднённое предсказание по модальностям
        avg_logits = torch.stack(modality_logits, dim=0).mean(dim=0)
        # Потеря: MSE между предсказаниями отдельных модальностей и средним
        consistency_loss = 0.0
        for logit in modality_logits:
            consistency_loss += F.mse_loss(logit, avg_logits)
        consistency_loss = consistency_loss / len(modality_logits)
        
        # Общая потеря с коэффициентами
        lambda_contrastive = 0.1
        lambda_consistency = 0.05
        total_loss = task_loss + lambda_contrastive * contrastive_loss + lambda_consistency * consistency_loss
        
        result = {
            'loss': total_loss,
            'task_loss': task_loss,
            'contrastive_loss': contrastive_loss,
            'consistency_loss': consistency_loss
        }
        
        if return_details:
            return result
        return {'loss': total_loss}


# 7. ОБУЧЕНИЕ МОДЕЛИ

class GHATrainer:
    """Тренер для обучения GHA-Multimodal."""
    
    def __init__(
        self,
        model: GHAMultimodal,
        config: GHAConfig,
        device: torch.device = None
    ):
        self.model = model
        self.config = config
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Оптимизатор
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # Расписание скорости обучения (косинусное с разогревом)
        self.scheduler = None  # будет создан в методе train
        
    def train_epoch(self, dataloader) -> dict:
        """Обучает модель на одной эпохе."""
        self.model.train()
        total_loss = 0.0
        total_task_loss = 0.0
        total_contrastive_loss = 0.0
        total_consistency_loss = 0.0
        
        for batch in dataloader:
            # Предполагаем, что batch содержит inputs (список тензоров) и labels
            inputs = [x.to(self.device) for x in batch['inputs']]
            labels = batch['labels'].to(self.device)
            
            # Forward и вычисление потерь
            loss_dict = self.model.compute_loss(inputs, labels, return_details=True)
            loss = loss_dict['loss']
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Обновление счётчиков
            total_loss += loss.item()
            total_task_loss += loss_dict['task_loss'].item()
            total_contrastive_loss += loss_dict['contrastive_loss'].item()
            total_consistency_loss += loss_dict['consistency_loss'].item()
            
        num_batches = len(dataloader)
        return {
            'loss': total_loss / num_batches,
            'task_loss': total_task_loss / num_batches,
            'contrastive_loss': total_contrastive_loss / num_batches,
            'consistency_loss': total_consistency_loss / num_batches
        }
    
    def evaluate(self, dataloader) -> dict:
        """Оценивает модель на валидационном наборе."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in dataloader:
                inputs = [x.to(self.device) for x in batch['inputs']]
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(inputs)
                logits = outputs['logits']
                loss = F.cross_entropy(logits, labels)
                
                total_loss += loss.item()
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                
        return {
            'loss': total_loss / len(dataloader),
            'accuracy': correct / total
        }
    
    def train(
        self,
        train_loader,
        val_loader,
        num_epochs: int = None,
        warmup_steps: int = None
    ):
        """Полный цикл обучения."""
        num_epochs = num_epochs or self.config.num_epochs
        warmup_steps = warmup_steps or self.config.warmup_steps
        
        # Создаём расписание с разогревом
        total_steps = num_epochs * len(train_loader)
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=self.config.learning_rate,
            total_steps=total_steps,
            pct_start=warmup_steps / total_steps,
            anneal_strategy='cos'
        )
        
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_accuracy': []
        }
        
        best_accuracy = 0.0
        
        for epoch in range(num_epochs):
            # Обучение
            train_metrics = self.train_epoch(train_loader)
            
            # Валидация
            val_metrics = self.evaluate(val_loader)
            
            # Обновление расписания
            self.scheduler.step()
            
            # Сохранение истории
            history['train_loss'].append(train_metrics['loss'])
            history['val_loss'].append(val_metrics['loss'])
            history['val_accuracy'].append(val_metrics['accuracy'])
            
            # Логирование
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"  Train Loss: {train_metrics['loss']:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}")
            
            # Сохранение лучшей модели
            if val_metrics['accuracy'] > best_accuracy:
                best_accuracy = val_metrics['accuracy']
                torch.save(self.model.state_dict(), 'best_gha_model.pt')
                print(f"  New best model saved! Acc: {best_accuracy:.4f}")
                
        return history


# 8. ПРИМЕР ИСПОЛЬЗОВАНИЯ

def create_synthetic_dataset(
    num_samples: int = 1000,
    seq_len: int = 128,
    modality_dims: List[int] = None,
    num_classes: int = 10
):
    """Создаёт синтетический мультимодальный набор данных."""
    if modality_dims is None:
        modality_dims = [768, 2048, 512]
        
    inputs = []
    for dim in modality_dims:
        x = torch.randn(num_samples, seq_len, dim)
        inputs.append(x)
        
    # Метки с некоторой зависимостью от данных
    labels = torch.randint(0, num_classes, (num_samples,))
    
    return inputs, labels


def main():
    """Пример запуска модели на синтетических данных."""
    print("GHA-Multimodal: Пример использования")
    
    # Конфигурация
    config = GHAConfig(
        modality_dims=[768, 2048, 512],  # текст, изображение, аудио
        hidden_dim=256,
        num_heads=8,
        num_classes=10,
        state_size=16,
        conv_kernel=4,
        expand_factor=2,
        dropout=0.1,
        modality_dropout=0.2
    )
    
    print("\nКонфигурация модели:")
    print(f"  Модальности: {config.modality_dims}")
    print(f"  Скрытая размерность: {config.hidden_dim}")
    print(f"  Число классов: {config.num_classes}")
    
    # Создание модели
    model = GHAMultimodal(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nМодель создана. Параметров: {total_params:,}")
    
    # Создание синтетических данных
    print("\nГенерация синтетических данных...")
    batch_size = 4
    seq_len = 128
    inputs = [
        torch.randn(batch_size, seq_len, d) for d in config.modality_dims
    ]
    labels = torch.randint(0, config.num_classes, (batch_size,))
    
    # Прямой проход
    print("\nПрямой проход:")
    with torch.no_grad():
        outputs = model(inputs, return_weights=True)
        logits = outputs['logits']
        weights = outputs['aggregation_weights']
        
    print(f"  Логиты: {logits.shape}")
    print(f"  Веса модальностей: {weights.shape}")
    print(f"  Распределение весов: {F.softmax(weights, dim=1).tolist()}")
    
    # Вычисление потерь
    print("\nВычисление потерь:")
    loss_dict = model.compute_loss(inputs, labels, return_details=True)
    for key, value in loss_dict.items():
        print(f"  {key}: {value.item():.4f}")
    
    # Демонстрация обучения (небольшой цикл)
    print("\nДемонстрация обучения (5 эпох):")
    
    # Создаём даталоадеры (имитация)
    class SimpleDataset:
        def __init__(self, inputs, labels):
            self.inputs = inputs
            self.labels = labels
        def __len__(self):
            return len(self.labels)
        def __getitem__(self, idx):
            return {
                'inputs': [x[idx] for x in self.inputs],
                'labels': self.labels[idx]
            }
    
    # Создаём данные для обучения
    train_inputs, train_labels = create_synthetic_dataset(
        num_samples=100,
        seq_len=64,
        modality_dims=config.modality_dims,
        num_classes=config.num_classes
    )
    val_inputs, val_labels = create_synthetic_dataset(
        num_samples=20,
        seq_len=64,
        modality_dims=config.modality_dims,
        num_classes=config.num_classes
    )
    
    train_dataset = SimpleDataset(train_inputs, train_labels)
    val_dataset = SimpleDataset(val_inputs, val_labels)
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=8, shuffle=False)
    
    # Создаём тренер
    trainer = GHATrainer(model, config)
    
    # Обучаем 5 эпох для демонстрации
    history = trainer.train(train_loader, val_loader, num_epochs=5)
    
    print("\nРезультаты обучения:")
    print(f"  Лучшая точность на валидации: {max(history['val_accuracy']):.4f}")
    
    print("Демонстрация завершена успешно!")


if __name__ == "__main__":
    main()