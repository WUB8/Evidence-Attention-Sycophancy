# ================================================================================================
# Authors:      Tuyet Tu, Bijun Wu, Shiv Patel, Mohammad Shahid Mahmood
#
# What it does: Exports the span and attention-share helpers.
# Output:       None.
# Pipeline:     Model runs (dialogues -> replies + attention shares). Entry point to the
#               attention code.
#               Full pipeline: data -> dialogues -> model runs -> pilot checks -> answer reading -> analysis.
# ================================================================================================
from .spans import Span, render_with_spans
from .shares import attention_shares, last_token_attention

__all__ = ["Span", "render_with_spans", "attention_shares", "last_token_attention"]
