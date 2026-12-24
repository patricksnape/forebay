# Text

A [`forebay.Text`][forebay.Text] source reads captions or other strings. Pass it these to
change the text and to turn it into tokens. The [Text guide](../guides/text.md) has
examples.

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
