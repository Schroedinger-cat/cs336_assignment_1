import torch
import torch.nn as nn
from jinja2.compiler import generate

from Transfomer_Block import (EmbeddingBlock,
                              RMSNorm, RotaryPositionEmbedding,
                              LinearBlock, CausalSelfAttention, SwiGLU, softmax)

class TransformerBlock(nn.Module):
    def __init__(self,d_model:int,num_heads:int,d_ff:int,context_length:int,
                 theta:float,device=None,dtype=None,
                 use_rms_norm:bool=True,
                 norm_mode:str = 'pre',
                 ffn_type: str = 'swiglu'
                 ):
        super().__init__()
        self.use_rms_norm = use_rms_norm
        self.norm_mode = norm_mode
        self.ffn_type = ffn_type

        #1.初始化attention
        self.attn = CausalSelfAttention(d_model= d_model, num_head = num_heads,
                                        context_length = context_length,theta = theta,
                                        device = device,dtype = dtype)

        #2.初始化norm
        if use_rms_norm:
            self.ln1 = nn.RMSNorm(d_model,device= device,dtype = dtype)
            self.ln2 = nn.RMSNorm(d_model,device= device,dtype = dtype)
        else:
            self.ln1 = nn.Identity()
            self.ln2 = nn.Identity()

        #3.初始化FFN
        if ffn_type == 'swiglu':
            self.ffn = SwiGLU(d_model,d_ff,device = device,dtype = dtype)
        elif ffn_type == 'silu':
            d_ff = 4*d_model
            self.ffn = nn.Sequential(LinearBlock(d_model,d_ff,device = device,dtype = dtype),
                                     nn.SiLU(),
                                     LinearBlock(d_ff,d_model,device = device,dtype = dtype))
        else:
            raise ValueError('Unknown ffn_type: {}'.format(ffn_type))

    def forward(self, x ,token_positions):
        if self.norm_mode == 'pre':
            x = x + self.attn(self.ln1(x),token_positions)
            x = x + self.ffn(self.ln2(x))
        elif self.norm_mode == 'post':
            x =  self.ln1(x + self.attn(x,token_positions=token_positions))
            x =  self.ln2(x + self.ffn(x))
        else:
            raise ValueError('Unknown norm_type: {}'.format(self.norm_mode))

        return x

class TransformerLM(nn.Module):
    def __init__(self,vocab_size:int,context_length:int,
                 d_model:int,num_layers:int,num_heads:int,
                 d_ff:int,rope_theta:float,device=None,dtype=None,
                 use_rms_norm:bool=True,norm_mode:str = 'pre',
                 ffn_type: str = 'swiglu'):
        super().__init__()
        self.context_length = context_length

        #1.Embedding层
        self.token_embedding = nn.Embedding(vocab_size,d_model,device = device,dtype = dtype)

        #2.Transformer Block堆叠
        self.layer = nn.ModuleList([TransformerBlock(d_model,num_heads,d_ff,context_length,rope_theta,
                                                    device = device,dtype = dtype,
                                                    use_rms_norm = use_rms_norm,
                                                    norm_mode = norm_mode,
                                                    ffn_type = ffn_type)
                                    for _ in range(num_layers)
                                    ])

        #3.输出层
        if use_rms_norm:
            self.In_final = nn.RMSNorm(d_model,device= device,dtype = dtype)
        else:
            self.In_final = nn.Identity()
        self.Im_head = nn.Linear(d_model,vocab_size,device = device,dtype = dtype)

    def forward(self, x ,token_ids):
        b ,s = token_ids.shape
        token_positions = torch.arange(s,device = token_ids.device).unsqueeze(0).expand(b,s)
        #1.Embedding
        x = self.token_embedding(token_ids)

        #2.逐层通过Transformer Block
        for layer in self.layer:
            x = layer(x,token_positions=token_positions)

        #3.归一化
        x = self.In_final(x)

        #4.投影到词表空间
        return self.Im_head(x)

    @torch.no_grad()
    def generate(self,prompt_ids,max_new_tokens,eos_token_id,temperature:float=1.0,top_p:float=1.0):
        self.eval()
        generated = prompt_ids.clone()
        for _ in range(max_new_tokens):
            idx_cond = generated[:,-self.context_length:]
            logits = self.forward(idx_cond)
            logits = logits[:,-1,:]
            if temperature != 1.0:
                logits = logits / (temperature + 1e-8)
            if top_p < 1.0:
                logits = self.top_p_filter(logits,top_p)
            probs = softmax(logits,dim=-1)
            next_token = torch.multinomial(probs,1)
            generated = torch.cat((generated,next_token),dim=1)
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break
        return generated

    def top_p_filter(self,logits,eos_token_id,p:float):
        sorted_logits, sorted_indices = torch.sort(logits,descending = True,dim = -1)
        cumulative_probabilities = torch.cumsum(softmax(sorted_logits,dim=-1),dim = -1)
        sorted_indices_to_remove = cumulative_probabilities > p
        sorted_indices_to_remove[...,1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits = logits.masked_fill(indices_to_remove, float('-inf'))

        return logits














