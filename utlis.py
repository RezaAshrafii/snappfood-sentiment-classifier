import re

def normalize_text(text):
    text = str(text)
    text = text.replace("ي","ی").replace("ك","ک")
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\d+"," ", text)
    text = re.sub(r"\s+"," ", text).strip()
    return text
