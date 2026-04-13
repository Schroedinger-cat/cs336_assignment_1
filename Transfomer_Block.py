import torch
import torch.nn as nn
import math
from einops import rearrange
from torch import dtype
from torch.nn import factory_kwargs


#线性层：
class LinearBlock(nn.Module):
    def __init__(self, in_dim, out_dim,device=None,dtype=None):
        super().__init__()
        factory_kwargs = {'device': device,'dtype': dtype}
        self.weight = nn.Parameter(torch.empty(out_dim, in_dim, **factory_kwargs))
        std = ((2.0 / (in_dim + out_dim))) ** 0.5
        nn.init.trunc_normal_(self.weight, mean = 0,std=std,a=-3*std, b=3*std)

    def forward(self, x):
        return torch.einsum('...i,oi->...o', x, self.weight)

#Embedding层:
class EmbeddingBlock(nn.Module):
    def __init__(self, num_embedding,embedding_dim,device=None,dtype=None):
        super().__init__()
        factory_kwargs = {'device': device,'dtype': dtype}
        self.weight = nn.Parameter(torch.empty(num_embedding, embedding_dim, **factory_kwargs))
        std = 1.0
        nn.init.trunc_normal_(self.weight, mean = 0,std = std,a=-3*std, b=3*std)

    def forward(self, token_id):
        return self.weight[token_id]

#归一化层
class RMSNorm(nn.Module):
    def __init__(self, d_model,eps=1e-5, momentum=0.1, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {'device': device,'dtype': dtype}
        self.weight = nn.Parameter(torch.ones(d_model, **factory_kwargs))
        self.eps = eps

    def forward(self, x):
        # x : (batch_size,sequence_length,d_model)
        in_dtype = x.dtype
        x_float = x.to(torch.float32)
        ms = x_float.pow(2).mean(dim=-1, keepdim=True)
        rms = torch.sqrt(ms + self.eps)
        result = (x_float / rms)*self.weight
        return result.to(in_dtype)

#前馈网络
def silu_fn(in_dim):
    return in_dim * torch.sigmoid(in_dim)

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()
        self.d_ff = d_ff
        self.d_model = d_model
        self.w1 = LinearBlock(d_model, d_ff, device=device, dtype=dtype)
        self.w3 = LinearBlock(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = LinearBlock(d_ff, d_model, device=device, dtype=dtype)

    def forward(self, x):
        gate = silu_fn(self.w1(x))
        signal = self.w3(x)
        return self.w2(gate * signal)

#旋转位置编码
class RotaryPositionEmbedding(nn.Module):
    def __init__(self, theta:float, d_k:int, context_length:int, device=None, dtype=None):
        super().__init__()
        self.d_k = d_k
        powers = torch.arange(0,d_k,2,device=device).float()/d_k
        freqs = 1.0 / (theta ** powers)
        t = torch.arange(0, context_length, device=device).float()
        freqs_matrix = torch.outer(t, freqs)
        self.register_buffer('cos_cached', freqs_matrix.cos() ,persistent=False)
        self.register_buffer('sin_cached', freqs_matrix.sin() ,persistent=False)

    def forward(self, x, token_position):
        cos = self.cos_cached[token_position]
        sin = self.sin_cached[token_position]

        if x.ndim > cos.ndim and cos.ndim >= 3:
            cos = cos.unsqueeze(-1)
            sin = sin.unsqueeze(-1)

        x_even = x[...,0::2]
        x_odd = x[...,1::2]

        output = torch.empty_like(x)
        output[...,0::2] = x_even * cos - x_odd * sin
        output[...,1::2] = x_even * sin + x_odd * cos

        return output

def softmax(x,dim):
    x_max = x.max(dim=dim, keepdim=True).values
    x_stable = x - x_max #防止数值溢出
    exp_x = torch.exp(x_stable)
    sum_exp = torch.sum(exp_x, dim=dim, keepdim=True)
    return exp_x / sum_exp

def scaled_dot_product_attention(Q, K, V, mask):
    d_k = Q.size(-1)
    scores = torch.einsum('...nk,...mk->...nm', Q, K) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == False, float('inf'))
    probs = softmax (scores, dim=-1)
    output = torch.einsum('...nm,...mk->...nk',probs, V)
    return output

#注意力层
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, num_head ,bias ,context_length ,theta , device=None, dtype=None):
        super().__init__()
        assert d_model % num_head == 0
        self.d_model = d_model
        self.num_head = num_head
        self.d_k = d_model // num_head
        self.q_proj = nn.Linear(d_model, d_model,device=device,dtype=dtype)
        self.k_proj = nn.Linear(d_model, d_model,device=device,dtype=dtype)
        self.v_proj = nn.Linear(d_model, d_model,device=device,dtype=dtype)
        self.output_proj = nn.Linear(d_model, d_model,device=device,dtype=dtype)

        if theta is not None and context_length is not None:
            self.rope = RotaryPositionEmbedding(theta,self.d_k,context_length,device=device,dtype=dtype)
        else:
            self.rope = None

    def forward(self, x , token_position):
        b ,s ,d = x.shape
        q = rearrange(self.q_proj(x),'...s(h d) -> ...h s d',h = self.num_head)
        k = rearrange(self.k_proj(x),'...s(h d) -> ...h s d',h = self.num_head)
        v = rearrange(self.v_proj(x),'...s(h d) -> ...h s d',h = self.num_head)

        if self.rope is not None:
            if token_position is None:
                batch_dim = x.shape[:-2]
                token_position = torch.arange(s,device=x.device,dtype=x.dtype).expand(*batch_dim,s)

            q = self.rope(q, token_position)
            k = self.rope(k, token_position)

        mask = torch.tril(torch.ones(s,s,device=x.device,dtype=torch.bool))
        attn_out = scaled_dot_product_attention(q,k,v,mask)

        attn_out = rearrange(attn_out,'... h s d -> ...s (h d)')
        return self.output_proj(attn_out)
