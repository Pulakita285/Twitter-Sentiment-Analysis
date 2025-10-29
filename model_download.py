# model_name = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
# model_dir = "xlmr.sentiment"
model_name = "joeddav/xlm-roberta-large-xnli"
model_dir = "./xlmr.xnli"

from transformers import AutoTokenizer, AutoModelForSequenceClassification
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)
model.save_pretrained(model_dir)
tokenizer.save_pretrained(model_dir)