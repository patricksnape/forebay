# The dataset data/ds: the toy images indexed in place, each labelled by its
# parent directory. "Your first pipeline" builds the same dataset.
import forebay

forebay.index.files(
    "data/ds", "data/images/**/*.jpg", path=forebay.index.IMAGE_FOLDER
)
