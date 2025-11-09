import torch
import torch.nn as nn
import math


# -----------------------------------------------------------------------------
# 模块 1: 位置编码 (Positional Encoding)
# -----------------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        """
        参数:
            d_model (int): 词嵌入的维度 (Embedding dimension)
            dropout (float): Dropout 的概率
            max_len (int): 序列的最大长度
        """
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        # 初始化一个足够长的位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        # 创建一个位置张量 [max_len, 1]
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # 计算分母，使用 log 空间避免数值问题
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        # 计算正弦 (偶数索引)
        pe[:, 0::2] = torch.sin(position * div_term)
        # 计算余弦 (奇数索引)
        pe[:, 1::2] = torch.cos(position * div_term)
        # 增加一个 batch 维度，使其变为 [1, max_len, d_model]
        # 以便它可以直接广播并添加到 [batch_size, seq_len, d_model] 的词嵌入张量上
        pe = pe.unsqueeze(0)
        # 将 pe 注册为 buffer。buffer 是模型的状态的一部分，但不被视为模型参数（即不会被优化器更新）
        self.register_buffer('pe', pe)
    def forward(self, x):
        """
        参数: x (torch.Tensor): 词嵌入张量, shape [batch_size, seq_len, d_model]
        返回:torch.Tensor: 添加了位置编码的张量, shape [batch_size, seq_len, d_model]
        """
        # x.size(1) 是序列长度 (seq_len)。我们截取所需长度的位置编码 self.pe[:, :x.size(1), :]，并将其加到 x 上。
        x = x + self.pe[:, :x.size(1), :].requires_grad_(False)  # 位置编码不需要梯度
        return self.dropout(x)


# -----------------------------------------------------------------------------
# 模块 2: 多头注意力 (Multi-Head Attention)
# -----------------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        """
        参数:
            d_model (int): 模型的总维度 (必须能被 n_heads 整除)
            n_heads (int): 注意力头的数量
            dropout (float): Dropout 的概率
        """
        super(MultiHeadAttention, self).__init__()
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # 每个头的维度 (d_k)
        # 定义 Q, K, V 和输出的线性层
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(p=dropout)
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """
        实现缩放点积注意力
        公式: Attention(Q, K, V) = softmax( (QK^T) / sqrt(d_k) ) * V
        参数:
            Q (torch.Tensor): shape [batch_size, n_heads, seq_len_q, d_k]
            K (torch.Tensor): shape [batch_size, n_heads, seq_len_k, d_k]
            V (torch.Tensor): shape [batch_size, n_heads, seq_len_v, d_k] (seq_len_k == seq_len_v)
            mask (torch.Tensor, optional): 掩码.
        返回:
            (torch.Tensor, torch.Tensor): (注意力输出, 注意力权重)
        """
        # 1. 计算 QK^T
        # [batch_size, n_heads, seq_len_q, d_k] @ [batch_size, n_heads, d_k, seq_len_k]
        # -> [batch_size, n_heads, seq_len_q, seq_len_k]
        scores = torch.matmul(Q, K.transpose(-2, -1))
        # 2. 除以 sqrt(d_k)
        scores = scores / math.sqrt(self.d_k)
        # 3. 应用掩码 (Masking)
        # 掩码的 shape 必须可广播到 scores 的 shape
        if mask is not None:
            # 将掩码中为 True (或 1) 的位置设置为一个极小的负数 (e.g., -1e9)
            # 这样在 softmax 之后，这些位置的概率会接近 0
            scores = scores.masked_fill(mask == 0, -1e9)  #
        # 4. 应用 Softmax
        # 在最后一个维度 (seq_len_k) 上计算 softmax
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        # 5. 乘以 V
        # [batch_size, n_heads, seq_len_q, seq_len_k] @ [batch_size, n_heads, seq_len_v, d_k]
        # -> [batch_size, n_heads, seq_len_q, d_k]
        output = torch.matmul(attn_weights, V)
        return output, attn_weights
    def forward(self, query, key, value, mask=None):
        """
        参数:
            query (torch.Tensor): Q, shape [batch_size, seq_len_q, d_model]
            key (torch.Tensor): K, shape [batch_size, seq_len_k, d_model]
            value (torch.Tensor): V, shape [batch_size, seq_len_v, d_model]
            mask (torch.Tensor, optional): 掩码
        返回:
            torch.Tensor: 多头注意力的输出, shape [batch_size, seq_len_q, d_model]
        """
        batch_size = query.size(0)
        # 1. 线性投影: [batch_size, seq_len, d_model] -> [batch_size, seq_len, d_model]
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)
        # 2. 分割成 n_heads 个头:
        # [batch_size, seq_len, d_model] -> [batch_size, seq_len, n_heads, d_k]
        # 然后重排为: [batch_size, n_heads, seq_len, d_k]
        Q = Q.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        # 3. 计算缩放点积注意力
        # x shape: [batch_size, n_heads, seq_len_q, d_k]
        # attn_weights shape: [batch_size, n_heads, seq_len_q, seq_len_k]
        x, attn_weights = self.scaled_dot_product_attention(Q, K, V, mask=mask)
        # 4. 拼接 (Concat) 多头:
        # [batch_size, n_heads, seq_len_q, d_k] -> [batch_size, seq_len_q, n_heads, d_k]
        # 然后合并为: [batch_size, seq_len_q, d_model]
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        # 5. 最后的线性投影 (W_o)
        # [batch_size, seq_len_q, d_model] -> [batch_size, seq_len_q, d_model]
        output = self.W_o(x)
        return output


# -----------------------------------------------------------------------------
# 模块 3: 逐位置前馈网络 (Position-wise Feed-Forward Network)
# -----------------------------------------------------------------------------
class PositionwiseFeedForward(nn.Module):
    # FFN(x) = max(0, xW_1 + b_1)W_2 + b_2  (通常使用 ReLU 或 GELU)
    def __init__(self, d_model, d_ff, dropout=0.1):
        """
        参数:
            d_model (int): 模型的维度
            d_ff (int): FFN 内部隐藏层的维度 (通常是 d_model * 4)
            dropout (float): Dropout 的概率
        """
        super(PositionwiseFeedForward, self).__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)
    def forward(self, x):
        """
        参数:
            x (torch.Tensor): shape [batch_size, seq_len, d_model]
        返回:
            torch.Tensor: shape [batch_size, seq_len, d_model]
        """
        # x -> [batch_size, seq_len, d_ff]
        x = self.relu(self.fc1(x))
        # x -> [batch_size, seq_len, d_ff]
        x = self.dropout(x)
        # x -> [batch_size, seq_len, d_model]
        x = self.fc2(x)
        return x

# -----------------------------------------------------------------------------
# 模块 4: 残差连接 & 层归一化 (Residual & Layer Norm)
# -----------------------------------------------------------------------------
class ResidualLayerNorm(nn.Module):
    # 实现子层连接: LayerNorm(x + Sublayer(x))
    def __init__(self, d_model, dropout=0.1):
        """
        参数:
            d_model (int): 模型的维度
            dropout (float): Dropout 的概率
        """
        super(ResidualLayerNorm, self).__init__()
        # PyTorch 的 LayerNorm 默认在最后一个维度上操作
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=dropout)
    def forward(self, x, sublayer):
        """
        参数:
            x (torch.Tensor): 子层的输入
            sublayer (callable): 子层 (例如 MultiHeadAttention 或 FFN)
        返回:
            torch.Tensor: 子层连接的输出
        """
        # 1. 应用残差连接: x + Sublayer(x)
        # 2. 应用 Dropout
        # 3. 应用层归一化 (LayerNorm)
        return self.norm(x + self.dropout(sublayer(x)))


# -----------------------------------------------------------------------------
# 模块 5: 编码器层 (Encoder Layer)
# -----------------------------------------------------------------------------
class EncoderLayer(nn.Module):
    """
    一个 Encoder Layer 包含两个子层:
    1. Multi-Head Self-Attention
    2. Position-wise Feed-Forward Network
    """
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super(EncoderLayer, self).__init__()
        # 子层 1: Multi-Head Self-Attention
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.sublayer1 = ResidualLayerNorm(d_model, dropout)
        # 子层 2: Position-wise FFN
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.sublayer2 = ResidualLayerNorm(d_model, dropout)
    def forward(self, x, mask):
        """
        参数:
            x (torch.Tensor): 输入, shape [batch_size, seq_len, d_model]
            mask (torch.Tensor): 掩码 (用于 padding)
        返回:
            torch.Tensor: 编码器层的输出, shape [batch_size, seq_len, d_model]
        """
        # 1. Self-Attention 子层
        # 注意: Q, K, V 都是 x
        x = self.sublayer1(x, lambda x: self.self_attn(x, x, x, mask))
        # 2. FFN 子层
        x = self.sublayer2(x, self.feed_forward)
        return x

# -----------------------------------------------------------------------------
# 模块 6: 解码器层 (Decoder Layer)
# -----------------------------------------------------------------------------
class DecoderLayer(nn.Module):
    """
    一个 Decoder Layer 包含三个子层:
    1. Masked Multi-Head Self-Attention
    2. Multi-Head Cross-Attention (Encoder-Decoder Attention)
    3. Position-wise Feed-Forward Network
    """
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super(DecoderLayer, self).__init__()
        # 子层 1: Masked Multi-Head Self-Attention
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.sublayer1 = ResidualLayerNorm(d_model, dropout)
        # 子层 2: Cross-Attention
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.sublayer2 = ResidualLayerNorm(d_model, dropout)
        # 子层 3: Position-wise FFN
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.sublayer3 = ResidualLayerNorm(d_model, dropout)
    def forward(self, x, encoder_output, src_mask, tgt_mask):
        """
        参数:
            x (torch.Tensor): Decoder 的输入, shape [batch_size, tgt_seq_len, d_model]
            encoder_output (torch.Tensor): Encoder 的输出, shape [batch_size, src_seq_len, d_model]
            src_mask (torch.Tensor): 源掩码 (for padding)
            tgt_mask (torch.Tensor): 目标掩码 (for padding + future masking)
        返回:
            torch.Tensor: 解码器层的输出, shape [batch_size, tgt_seq_len, d_model]
        """
        # 1. Masked Self-Attention 子层 (Q=x, K=x, V=x)
        # 使用 tgt_mask 来防止关注未来的 token
        x = self.sublayer1(x, lambda x: self.self_attn(x, x, x, tgt_mask))
        # 2. Cross-Attention 子层
        # Q 来自 Decoder (x), K 和 V 来自 Encoder (encoder_output)
        # 使用 src_mask 来忽略 Encoder 输出中的 padding
        x = self.sublayer2(x, lambda x: self.cross_attn(x, encoder_output, encoder_output, src_mask))
        # 3. FFN 子层
        x = self.sublayer3(x, self.feed_forward)
        return x


# -----------------------------------------------------------------------------
# 模块 7: 编码器 (Encoder)
# -----------------------------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff, dropout=0.1, max_len=5000, use_pe=True):
        super(Encoder, self).__init__()
        self.d_model = d_model
        self.use_pe = use_pe
        self.tok_embedding = nn.Embedding(vocab_size, d_model)
        if self.use_pe:
            self.pos_encoding = PositionalEncoding(d_model, dropout, max_len)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)  # 最后的 LayerNorm
    def forward(self, x, mask):
        """
        参数:
            x (torch.Tensor): 源序列, shape [batch_size, src_seq_len]
            mask (torch.Tensor): 源掩码, shape [batch_size, 1, src_seq_len]
        返回:
            torch.Tensor: Encoder 输出, shape [batch_size, src_seq_len, d_model]
        """
        # 1. 词嵌入: [batch_size, src_seq_len] -> [batch_size, src_seq_len, d_model]
        x = self.tok_embedding(x) * math.sqrt(self.d_model)  # 遵循原论文的缩放
        # 2. 添加位置编码
        if self.use_pe:
            x = self.pos_encoding(x)
        # 3. 通过 N 个 EncoderLayer
        for layer in self.layers:
            x = layer(x, mask)
        # 4. 最后的 LayerNorm
        return self.norm(x)


# -----------------------------------------------------------------------------
# 模块 8: 解码器 (Decoder)
# -----------------------------------------------------------------------------
class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff, dropout=0.1, max_len=5000, use_pe=True):
        super(Decoder, self).__init__()
        self.d_model = d_model
        self.use_pe = use_pe
        self.tok_embedding = nn.Embedding(vocab_size, d_model)
        if self.use_pe:
            self.pos_encoding = PositionalEncoding(d_model, dropout, max_len)
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)  # 最后的 LayerNorm
    def forward(self, x, encoder_output, src_mask, tgt_mask):
        """
        参数:
            x (torch.Tensor): 目标序列, shape [batch_size, tgt_seq_len]
            encoder_output (torch.Tensor): Encoder 输出, shape [batch_size, src_seq_len, d_model]
            src_mask (torch.Tensor): 源掩码, shape [batch_size, 1, src_seq_len]
            tgt_mask (torch.Tensor): 目标掩码, shape [batch_size, tgt_seq_len, tgt_seq_len]
        返回:
            torch.Tensor: Decoder 输出, shape [batch_size, tgt_seq_len, d_model]
        """
        # 1. 词嵌入: [batch_size, tgt_seq_len] -> [batch_size, tgt_seq_len, d_model]
        x = self.tok_embedding(x) * math.sqrt(self.d_model)
        # 2. 添加位置编码
        if self.use_pe:
            x = self.pos_encoding(x)
        # 3. 通过 N 个 DecoderLayer
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        # 4. 最后的 LayerNorm
        return self.norm(x)

# -----------------------------------------------------------------------------
# 模块 9: 完整的 Transformer (Encoder-Decoder 模型)
# -----------------------------------------------------------------------------
class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model, n_layers, n_heads, d_ff,
                 dropout=0.1, max_len=5000, use_pe=True):
        super(Transformer, self).__init__()
        self.encoder = Encoder(src_vocab_size, d_model, n_layers, n_heads, d_ff, dropout, max_len, use_pe)
        self.decoder = Decoder(tgt_vocab_size, d_model, n_layers, n_heads, d_ff, dropout, max_len, use_pe)
        # 最后的线性层，将 Decoder 输出映射到目标词汇表
        self.final_linear = nn.Linear(d_model, tgt_vocab_size)
        # 初始化参数
        self._init_params()
    def _init_params(self):
        # 使用 Xavier/Glorot 初始化
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    def make_src_mask(self, src, pad_idx=0):
        """
        创建源序列的 padding 掩码
        参数:
            src (torch.Tensor): 源序列, shape [batch_size, src_seq_len]
            pad_idx (int): padding token 的索引
        返回:
            torch.Tensor: 源掩码, shape [batch_size, 1, 1, src_seq_len]
        """
        # src_mask shape: [batch_size, 1, src_seq_len]
        src_mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)
        # -> [batch_size, 1, 1, src_seq_len] (为了在 MultiHeadAttention 中广播)
        return src_mask
    def make_tgt_mask(self, tgt, pad_idx=0):
        """
        创建目标序列的 padding + future 掩码
        参数:
            tgt (torch.Tensor): 目标序列, shape [batch_size, tgt_seq_len]
            pad_idx (int): padding token 的索引
        返回:
            torch.Tensor: 目标掩码, shape [batch_size, 1, tgt_seq_len, tgt_seq_len]
        """
        # 1. 创建 Padding 掩码
        # tgt_pad_mask shape: [batch_size, 1, 1, tgt_seq_len]
        tgt_pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)
        # 2. 创建 Future 掩码 (Look-ahead mask)
        tgt_seq_len = tgt.size(1)
        # torch.tril 创建一个下三角矩阵
        # shape: [tgt_seq_len, tgt_seq_len]
        tgt_future_mask = torch.tril(torch.ones((tgt_seq_len, tgt_seq_len), device=tgt.device)).bool()
        # -> [1, 1, tgt_seq_len, tgt_seq_len]
        tgt_future_mask = tgt_future_mask.unsqueeze(0).unsqueeze(0)
        # 3. 合并两种掩码
        # [batch_size, 1, 1, tgt_seq_len] & [1, 1, tgt_seq_len, tgt_seq_len]
        # -> [batch_size, 1, tgt_seq_len, tgt_seq_len]
        tgt_mask = tgt_pad_mask & tgt_future_mask
        return tgt_mask
    def forward(self, src, tgt):
        """
        参数:
            src (torch.Tensor): 源序列 (token IDs), shape [batch_size, src_seq_len]
            tgt (torch.Tensor): 目标序列 (token IDs), shape [batch_size, tgt_seq_len]
        返回:
            torch.Tensor: 最终输出 (logits), shape [batch_size, tgt_seq_len, tgt_vocab_size]
        """
        # 1. 创建掩码
        # src_mask shape: [batch_size, 1, 1, src_seq_len]
        # tgt_mask shape: [batch_size, 1, tgt_seq_len, tgt_seq_len]
        src_mask = self.make_src_mask(src)
        tgt_mask = self.make_tgt_mask(tgt)
        # 2. Encoder 前向传播
        # encoder_output shape: [batch_size, src_seq_len, d_model]
        encoder_output = self.encoder(src, src_mask)
        # 3. Decoder 前向传播
        # decoder_output shape: [batch_size, tgt_seq_len, d_model]
        decoder_output = self.decoder(tgt, encoder_output, src_mask, tgt_mask)
        # 4. 最后的线性层
        # output shape: [batch_size, tgt_seq_len, tgt_vocab_size]
        output = self.final_linear(decoder_output)
        return output