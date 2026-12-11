# %% imports:  # noqa: CPY001, D100, INP001
import os
from datetime import datetime

import gensim.downloader

from codenames_solvers.models import load_language

models_names = ["glove-wiki-gigaword-50"]
LARGE_MODEL_NAMES = ["glove-wiki-gigaword-100", "glove-wiki-gigaword-300"]

# %% Download and save:
begin_time = datetime.now()  # noqa: DTZ005
for model_name in models_names:
    begin_time = datetime.now()  # noqa: DTZ005
    # Download:
    temp_model = gensim.downloader.load(model_name)
    print(f"loaded {model_name}")  # noqa: T201
    print(datetime.now() - begin_time)  # noqa: DTZ005, T201
    # Save:
    out_file = os.path.join("language_data", "english", f"{model_name}.bin")  # noqa: PTH118
    temp_model.save_word2vec_format(out_file, binary=True)
    print(datetime.now() - begin_time)  # noqa: DTZ005, T201
    print(f"saved {model_name}")  # noqa: T201

# %% Try it
m = load_language("english", "wiki-50")
