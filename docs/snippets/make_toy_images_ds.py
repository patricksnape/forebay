# data/ds: the toy images indexed in place, label from the parent directory (as in "Your first pipeline").
from forebay.tools.index_files import index_files

index_files("data/ds", "data/images/**/*.jpg", label="parent")
