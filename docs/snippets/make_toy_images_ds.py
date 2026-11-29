# data/ds: the toy images indexed in place, label from the parent directory (as in "Your first pipeline").
import forebay

forebay.index.files("data/ds", "data/images/**/*.jpg", label="parent")
