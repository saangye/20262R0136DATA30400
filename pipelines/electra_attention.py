"""SDPA compatibility for the legacy absolute-position ELECTRA encoder."""

import torch
from transformers.models.electra.modeling_electra import ElectraSelfAttention


class ElectraEncoderSdpa(ElectraSelfAttention):
    """Keep all pretrained projections and use PyTorch SDPA for encoder self-attention."""

    def forward(self, hidden_states, attention_mask=None, head_mask=None, encoder_hidden_states=None,
                encoder_attention_mask=None, past_key_value=None, output_attentions=False):
        if (self.is_decoder or self.position_embedding_type != "absolute" or head_mask is not None
                or encoder_hidden_states is not None or encoder_attention_mask is not None
                or past_key_value is not None or output_attentions):
            return super().forward(hidden_states, attention_mask, head_mask, encoder_hidden_states,
                                   encoder_attention_mask, past_key_value, output_attentions)
        query = self.transpose_for_scores(self.query(hidden_states))
        key = self.transpose_for_scores(self.key(hidden_states))
        value = self.transpose_for_scores(self.value(hidden_states))
        if attention_mask is not None:
            attention_mask = attention_mask.to(dtype=query.dtype)
            length = attention_mask.shape[-1]
            if length % 8:
                attention_mask = torch.nn.functional.pad(attention_mask, (0, (-length) % 8))[..., :length]
        hidden = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask,
            dropout_p=self.dropout.p if self.training else 0.,
        )
        return (hidden.transpose(1, 2).contiguous().flatten(2),)
