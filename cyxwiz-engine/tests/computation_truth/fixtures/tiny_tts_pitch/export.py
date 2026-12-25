# Mel to Audio 'Mel to Audio' is left out: it turns the Mel into sound in Speak only and takes no part in training.
# The model below reads what these steps make of the recordings. The code does not do them; a setting that is not
# named has its default.
# - Mel Spectrogram 'Mel Spectrogram': n_fft = 256, hop_length = 128, n_mels = 40
# - Normalize 'Normalize': statistics = per_bin
# Auto-generated PyTorch model from CyxWiz Node Editor
# Generated at: (not stamped)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import math
import numpy as np

def masked_loss(criterion, output, target, lengths, reduction='mean'):
    """criterion with reduction='none'; only each row's first lengths[b] steps count."""
    steps = torch.arange(target.shape[1], device=target.device)
    mask = (steps[None, :] < lengths.to(target.device)[:, None]).to(output.dtype)
    mask = mask.view(mask.shape + (1,) * (output.dim() - 2))
    per_element = criterion(output, target.view_as(output).to(output.dtype)) * mask
    if reduction == 'sum':
        return per_element.sum()
    return per_element.sum() / (mask.sum() * output[0, 0].numel())

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-np.log(10000.0) / d_model))
        encoding = torch.zeros(1, max_len, d_model)
        encoding[0, :, 0::2] = torch.sin(position * div_term)
        encoding[0, :, 1::2] = torch.cos(position * div_term[:encoding[0, :, 1::2].shape[-1]])
        self.register_buffer('encoding', encoding)

    def forward(self, x):
        if x.size(1) > self.encoding.size(1):
            raise ValueError('sequence length exceeds max_sequence_length')
        return x + self.encoding[:, :x.size(1), :]

def configure_ffn_dropout(block, probability):
    block.dropout.p = probability
    return block

class CausalTransformerDecoderBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, norm_first=False, ffn_dropout=0.0):
        super().__init__()
        self.block = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True, norm_first=norm_first)
        self.block.dropout.p = ffn_dropout

    def forward(self, x):
        causal_mask = torch.triu(torch.ones(x.size(1), x.size(1), device=x.device, dtype=torch.bool), diagonal=1)
        return self.block(x, src_mask=causal_mask)

class SquaredReLU(nn.Module):
    def forward(self, x):
        return torch.relu(x).square()

class ConfigurableAttention(nn.Module):
    # Self-attention with the CyxWiz options; returns (output, None) like nn.MultiheadAttention (key/value args unused).
    def __init__(self, d_model, nhead, dropout=0.0, bias=True, num_kv_heads=0, causal=True, qk_norm=False,
                 norm_eps=1e-5, position_encoding='none', rope_base=10000.0, rope_fraction=1.0,
                 sliding_window=0, logit_softcap=0.0):
        super().__init__()
        self.nhead, self.kv_heads, self.head_dim = nhead, num_kv_heads or nhead, d_model // nhead
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, self.kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(d_model, self.kv_heads * self.head_dim, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        # QK-norm: per-head RMSNorm of queries and keys before the scores (OLMo 2, Gemma 3, Qwen3)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=norm_eps) if qk_norm else None
        self.k_norm = nn.RMSNorm(self.head_dim, eps=norm_eps) if qk_norm else None
        self.causal, self.position_encoding, self.rope_base = causal, position_encoding, rope_base
        self.rope_dims = int(rope_fraction * self.head_dim / 2 + 1e-6) * 2
        self.sliding_window, self.logit_softcap, self.dropout = sliding_window, logit_softcap, nn.Dropout(dropout)

    def _rotary(self, x):
        # half-split RoPE on the first rope_dims features: x*cos + rotate_half(x)*sin, base^(-2i/rope_dims)
        seq, dim = x.size(-2), self.rope_dims
        inv_freq = self.rope_base ** (-torch.arange(0, dim, 2, device=x.device, dtype=x.dtype) / dim)
        angle = torch.arange(seq, device=x.device, dtype=x.dtype)[:, None] * inv_freq[None, :]
        cos, sin = torch.cat([angle.cos(), angle.cos()], -1), torch.cat([angle.sin(), angle.sin()], -1)
        rot, rest = x[..., :dim], x[..., dim:]
        x1, x2 = rot[..., :dim // 2], rot[..., dim // 2:]
        return torch.cat([rot * cos + torch.cat([-x2, x1], -1) * sin, rest], -1)

    def _alibi_slopes(self):
        # Press et al. 2022, including head counts that are not a power of two
        power_of_two = lambda n: [(2.0 ** (-8.0 / n)) ** i for i in range(1, n + 1)]
        closest = 2 ** math.floor(math.log2(self.nhead))
        return power_of_two(closest) + power_of_two(2 * closest)[0::2][:self.nhead - closest]

    def forward(self, x, key=None, value=None, need_weights=False, key_padding_mask=None):
        batch, seq, width = x.shape
        q = self.q_proj(x).view(batch, seq, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.position_encoding == 'rope':
            q, k = self._rotary(q), self._rotary(k)
        groups = self.nhead // self.kv_heads
        k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        if self.logit_softcap > 0:
            scores = self.logit_softcap * torch.tanh(scores / self.logit_softcap)
        pos = torch.arange(seq, device=x.device)
        if self.position_encoding == 'alibi':
            slopes = torch.tensor(self._alibi_slopes(), device=x.device, dtype=x.dtype)
            scores = scores + slopes[:, None, None] * (pos[None, :] - pos[:, None]).to(x.dtype)
        if self.causal:
            hidden = pos[None, :] > pos[:, None]
            if self.sliding_window > 0:
                hidden = hidden | (pos[:, None] - pos[None, :] >= self.sliding_window)
            scores = scores.masked_fill(hidden, float('-inf'))
        if key_padding_mask is not None:  # True: a pad key, no attention
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float('-inf'))
        context = self.dropout(torch.softmax(scores, -1)) @ v
        return self.out_proj(context.transpose(1, 2).reshape(batch, seq, width)), None

class ConfigurableCausalDecoderBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.0, norm_first=False, ffn_dropout=0.0,
                 norm_type='layer_norm', norm_eps=1e-5, ffn_type='mlp', ffn_activation='relu', ffn_bias=True,
                 position_encoding='external', rope_base=10000.0, attention_bias=True, qk_norm=False,
                 rope_fraction=1.0, block_layout='sequential', sandwich_norm=False, residual_init_scale=1.0,
                 attn_logit_softcap=0.0, sliding_window=0, num_kv_heads=0):
        super().__init__()
        self.norm_first, self.parallel = norm_first, block_layout == 'parallel'
        self.self_attn = ConfigurableAttention(d_model, nhead, dropout, attention_bias, num_kv_heads, True, qk_norm,
                                               norm_eps, 'none' if position_encoding == 'external' else position_encoding,
                                               rope_base, rope_fraction, sliding_window, attn_logit_softcap)
        make_norm = (lambda: nn.RMSNorm(d_model, eps=norm_eps)) if norm_type == 'rms_norm' else (lambda: nn.LayerNorm(d_model, eps=norm_eps))
        self.norm1 = make_norm()
        self.norm2 = None if self.parallel else make_norm()  # parallel blocks share norm1
        # sandwich norm (Gemma 2/3): also normalize each sub-layer output before the residual add
        self.post_attn_norm = make_norm() if sandwich_norm else None
        self.post_ffn_norm = make_norm() if sandwich_norm else None
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=ffn_bias)  # up
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=ffn_bias)  # down
        self.gate = nn.Linear(d_model, dim_feedforward, bias=ffn_bias) if ffn_type == 'gated' else None
        self.act = {'relu': nn.ReLU(), 'gelu': nn.GELU(approximate='tanh'), 'gelu_exact': nn.GELU(), 'silu': nn.SiLU(),
                    'mish': nn.Mish(), 'elu': nn.ELU(), 'selu': nn.SELU(), 'leaky_relu': nn.LeakyReLU(0.01),
                    'sigmoid': nn.Sigmoid(), 'tanh': nn.Tanh(), 'hardswish': nn.Hardswish(),
                    'squared_relu': SquaredReLU()}[ffn_activation]
        self.dropout1, self.dropout3, self.ffn_dropout = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(ffn_dropout)
        if residual_init_scale != 1.0:
            with torch.no_grad():  # GPT-2 style scaled init of the residual output projections
                self.self_attn.out_proj.weight.mul_(residual_init_scale)
                self.linear2.weight.mul_(residual_init_scale)

    def _ffn(self, x):
        hidden = self.act(self.gate(x)) * self.linear1(x) if self.gate is not None else self.act(self.linear1(x))
        return self.linear2(self.ffn_dropout(hidden))

    def forward(self, x):
        attend = lambda h: self.self_attn(h)[0]
        if self.parallel:
            h = self.norm1(x)
            return x + self.dropout1(attend(h)) + self.dropout3(self._ffn(h))
        if self.post_attn_norm is not None:
            x = x + self.dropout1(self.post_attn_norm(attend(self.norm1(x))))
            return x + self.dropout3(self.post_ffn_norm(self._ffn(self.norm2(x))))
        if self.norm_first:
            x = x + self.dropout1(attend(self.norm1(x)))
            return x + self.dropout3(self._ffn(self.norm2(x)))
        x = self.norm1(x + self.dropout1(attend(x)))
        return self.norm2(x + self.dropout3(self._ffn(x)))

class LearnedPositionalEncoding(nn.Module):
    # GPT-2 learned absolute positions: x + weight[:seq_len]
    def __init__(self, d_model, max_len=512):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(max_len, d_model) * 0.02)

    def forward(self, x):
        return x + self.weight[:x.size(1)]

class LengthRegulator(nn.Module):
    # FastSpeech's length regulator, as the Engine computes it: token t of row b repeated durations[b, t] times, by
    # one alignment matrix [batch, frames, tokens] and one batched matmul (its backward carries the frames' gradient
    # to the tokens). Training reads the durations (whole frames, 0 on padded tokens); Speak (durations None) reads
    # the duration head: max(1, floor(frames x duration_scale + 0.5)) on each real token, 0 after the text (halves
    # round up, as the Engine rounds them, not to even).
    def __init__(self, predicted_form='log1p', duration_scale=1.0):
        super().__init__()
        self.predicted_form, self.duration_scale = predicted_form, duration_scale

    def speak_durations(self, predicted, token_lengths=None):
        p = predicted.reshape(predicted.size(0), predicted.size(1)).float()
        frames = torch.expm1(p) if self.predicted_form == 'log1p' else p
        frames = torch.floor(frames * self.duration_scale + 0.5).clamp(min=1.0)
        if token_lengths is not None:
            real = torch.arange(frames.size(1), device=frames.device)[None, :] < token_lengths.to(frames.device)[:, None]
            frames = torch.where(real, frames, 0.0)
        return frames.long()

    def forward(self, encodings, durations=None, predicted=None, token_lengths=None, max_frames=None):
        # The frames [batch, frames, features] and each row's own frames (its sum of durations, cut at the frame
        # count): the frame count is max_frames (the recordings' padded length), else the longest row's sum.
        if durations is None:
            durations = self.speak_durations(predicted, token_lengths)
        durations = durations.to(encodings.device).long()
        end = durations.cumsum(1)
        frames = max(int(end[:, -1].max()), 1) if max_frames is None else max_frames
        steps = torch.arange(frames, device=encodings.device)[None, :, None]
        alignment = ((steps >= (end - durations)[:, None, :]) & (steps < end[:, None, :])).to(encodings.dtype)
        return torch.bmm(alignment, encodings), end[:, -1].clamp(0, frames).cpu()

class DurationAverage(nn.Module):
    # One value per token from one per frame (FastPitch's pitch per character), as the Engine computes it, with
    # no gradient: the mean of each token's frames, every frame counted by its weight, 0 for a token without a
    # weighted frame; the Length Regulator's alignment matrix, transposed, and one batched matmul. Speak has no
    # frames (values None): the predictions themselves, 0 after the text. Returns [batch, tokens, 1].
    def forward(self, values=None, weights=None, durations=None, predicted=None, token_lengths=None):
        with torch.no_grad():
            if values is None:
                spoken = predicted.reshape(predicted.size(0), predicted.size(1), 1)
                if token_lengths is None:
                    return spoken
                real = torch.arange(spoken.size(1), device=spoken.device)[None, :] < token_lengths.to(spoken.device)[:, None]
                return torch.where(real[:, :, None], spoken, 0.0)
            value = values.reshape(values.size(0), values.size(1))
            weight = torch.ones_like(value) if weights is None else weights.reshape(value.shape).to(value.dtype)
            durations = durations.to(value.device).long()
            end = durations.cumsum(1)
            steps = torch.arange(value.size(1), device=value.device)[None, :, None]
            alignment = ((steps >= (end - durations)[:, None, :]) & (steps < end[:, None, :])).to(value.dtype)
            weight = torch.where(alignment.sum(2) > 0, weight, 0.0)  # no token's frame: its value is not read
            weighted = torch.where(weight != 0, value * weight, 0.0)
            total = torch.bmm(alignment.transpose(1, 2), torch.stack([weighted, weight], 2))
            return torch.where(total[:, :, 1:] != 0, total[:, :, :1] / total[:, :, 1:], 0.0)

def past_steps(x, lengths):
    """[batch, steps], True after each row's own steps of x [batch, steps, features]."""
    return torch.arange(x.size(1), device=x.device)[None, :] >= lengths.to(x.device)[:, None]

class GeneratedModel(nn.Module):
    def __init__(self):
        super(GeneratedModel, self).__init__()
        self.layer0 = nn.Embedding(num_embeddings=32, embedding_dim=32)
        self.layer1 = nn.Embedding(num_embeddings=3, embedding_dim=32)
        self.layer2 = PositionalEncoding(d_model=32, max_len=512)
        self.layer3 = configure_ffn_dropout(nn.TransformerEncoderLayer(d_model=32, nhead=2, dim_feedforward=64, dropout=0.0, batch_first=True, norm_first=False), 0.0)
        self.layer4 = configure_ffn_dropout(nn.TransformerEncoderLayer(d_model=32, nhead=2, dim_feedforward=64, dropout=0.0, batch_first=True, norm_first=False), 0.0)
        self.layer5 = nn.LazyLinear(1)
        self.layer6 = nn.LazyLinear(1)
        self.layer7 = DurationAverage()
        self.layer8 = nn.LazyConv1d(out_channels=32, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=True)
        self.layer9 = LengthRegulator(predicted_form='log1p', duration_scale=1.0)
        self.layer10 = configure_ffn_dropout(nn.TransformerEncoderLayer(d_model=32, nhead=2, dim_feedforward=64, dropout=0.0, batch_first=True, norm_first=False), 0.0)
        self.layer11 = configure_ffn_dropout(nn.TransformerEncoderLayer(d_model=32, nhead=2, dim_feedforward=64, dropout=0.0, batch_first=True, norm_first=False), 0.0)
        self.layer12 = nn.LazyLinear(40)

    def forward(self, text, speaker, durations, pitch, voiced):
        # One argument per part of the Data Input, in pin order, as the Engine's batches give them (a part after a feature node: its features)
        # pitch, voiced: [batch, frames, 1] on the audio's frames, measured by the Engine's Pitch node and not by this script: (ln Hz - mean) / std of the Train recordings' voiced frames, 0 where unvoiced; voiced is 1 or 0
        # Each text row's real tokens: padded at the end with 0 (the Engine reads the same lengths)
        text_lengths = (text != 0).sum(dim=1).clamp(min=1).cpu()
        text_key_padding = torch.arange(text.size(1), device=text.device)[None, :] >= text_lengths.to(text.device)[:, None]  # True: a pad key, no attention
        x = text
        x = self.layer0(x)
        v4 = x
        x = speaker
        x = self.layer1(x)
        v8 = x
        x = v4
        x = self.layer2(x)
        v5 = x
        x = v8
        x = x.unsqueeze(1)  # the node's dim 0, counted after the batch
        v9 = x
        x = v5
        x = self.layer3(x, src_key_padding_mask=text_key_padding)
        x = self.layer4(x, src_key_padding_mask=text_key_padding)
        v7 = x
        x = v7 + v9
        v10 = x
        x = self.layer5(x)
        v11 = x
        x = v10
        x = self.layer6(x)
        v26 = x
        x = self.layer7(pitch, voiced, durations, v26, text_lengths)  # each character's mean over its frames, no gradient
        v23 = x
        x = x.masked_fill(past_steps(x, text_lengths)[..., None], 0.0)  # the padding after each row's own steps
        x = self.layer8(x.transpose(1, 2)).transpose(1, 2)  # over [batch, channels, steps]
        x = x.masked_fill(past_steps(x, text_lengths)[..., None], 0.0)
        v24 = x
        x = v10 + v24
        v25 = x
        x, v13_lengths = self.layer9(v25, durations, v11, text_lengths)  # each character's vector repeated by its durations
        v13_key_padding = torch.arange(x.size(1), device=x.device)[None, :] >= v13_lengths.to(x.device)[:, None]  # True: a frame past the row's own, no attention
        x = self.layer10(x, src_key_padding_mask=v13_key_padding)
        x = self.layer11(x, src_key_padding_mask=v13_key_padding)
        x = self.layer12(x)
        return x, v11, v26, v23  # one prediction per loss, in the losses' order, then the targets the model made (a pitch, or durations, per character)

# Training setup
if __name__ == '__main__':
    # Create model
    model = GeneratedModel()
    print(model)

    # Losses (from the graph's loss nodes, in their order) and optimizer (from its optimizer node)
    criterion_audio = nn.L1Loss(reduction='none')
    criterion_durations = nn.MSELoss(reduction='none')
    criterion_average_pitch = nn.MSELoss(reduction='none')
    optimizer = optim.Adam(model.parameters(), lr=0.002, betas=(0.9, 0.999), eps=1e-8)

    # TODO: Add your training data here
    # Example training loop:
    # for epoch in range(num_epochs):
    #     for batch_idx, (text, speaker, durations, pitch, voiced, audio, audio_lengths, durations_lengths) in enumerate(train_loader):
    #         optimizer.zero_grad()
    #         audio_pred, durations_pred, average_pitch_pred, average_pitch = model(text, speaker, durations, pitch, voiced)
    #         average_pitch_lengths = (text != 0).sum(dim=1).clamp(min=1)  # one per character: the text's lengths
    #         durations_log = torch.log1p(durations.float())  # Targets: log(1 + target)
    #         loss = 1 * masked_loss(criterion_audio, audio_pred, audio, audio_lengths, 'mean') + 0.1 * masked_loss(criterion_durations, durations_pred, durations_log, durations_lengths, 'mean') + 0.1 * masked_loss(criterion_average_pitch, average_pitch_pred, average_pitch, average_pitch_lengths, 'mean')
    #         loss.backward()
    #         torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    #         optimizer.step()
