# The dataset data/ds: the toy images indexed in place, each labelled by its
# parent directory. "Read your first batch" builds the same dataset.
import forebay

forebay.index.files(
    "data/ds",
    "data/images/**/*.jpg",
    fields_from_path=forebay.index.IMAGE_FOLDER,
)
