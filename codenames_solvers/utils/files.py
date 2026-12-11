import os  # noqa: CPY001, D100


def get_exports_folder(*sub_folders) -> str:  # noqa: ANN002, D103
    sub_folders_strings = (str(folder_name) for folder_name in sub_folders)
    folder_path = os.path.join("exports", *sub_folders_strings)  # noqa: PTH118
    if not os.path.exists(folder_path):  # noqa: PTH110
        os.makedirs(folder_path, exist_ok=True)  # noqa: PTH103
    return folder_path
