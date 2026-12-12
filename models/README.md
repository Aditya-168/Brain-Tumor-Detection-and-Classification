# Local model artifacts
Training produces `brain_tumor_best_efficientnet.pth`, `brain_tumor_resnet50_final.pth` and `stacking_meta.json` here. These are deliberately not included. Use only authorized, trusted checkpoints. The stacking model is stored as numeric JSON instead of an executable pickle.

Original notebooks may have saved bare state dictionaries or used a pickle meta-model. This refactor expects a dictionary with model_state_dict, class_names, mean and std, and a numeric JSON meta-model. Do not load arbitrary pickle files or assume a raw checkpoint uses the required class mapping. Retrain from authorized data, or convert trusted artifacts privately only after checking their provenance and metadata.
