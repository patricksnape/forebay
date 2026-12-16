# Text

Pass these to [`Pipeline.text`][forebay.Pipeline.text]. The [Text guide](../guides/text.md) has examples.

## Tokenizer

::: forebay.text.Tokenizer
    options:
      heading_level: 3

## Text ops

These change a caption before it is tokenized. They run in the order you give them.

::: forebay.text.Choice
    options:
      heading_level: 3

::: forebay.text.Longest
    options:
      heading_level: 3

::: forebay.text.TagShuffle
    options:
      heading_level: 3

::: forebay.text.TagDropout
    options:
      heading_level: 3

::: forebay.text.CaptionDropout
    options:
      heading_level: 3
