import os
from dotenv import load_dotenv
from transformers import AutoTokenizer

# 加载环境变量
load_dotenv()

# 从环境变量获取模型路径
model_path = os.getenv('LLAMA_3_2_3B_INSTRUCT_PATH')
if not model_path:
    raise ValueError("LLAMA_3_2_3B_INSTRUCT_PATH 环境变量未设置，请在 .env 文件中配置")

# 加载 LLaMA 3 的 tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)

# 输入文本
text = 'views : pa and lateral views provided. [device] no findings. [lung] region : lung. tag : hyperinflation. interpretation : the chest is hyperinflated. region : lung. tag : opacity. interpretation : an opacity projects over the lingula. [cardiomediastinum] no findings. [vessel] no findings. [bones] region : spine. tag : degenerative changes. severity : moderate. interpretation : there are moderate mid thoracic spinal degenerative changes. [diaphragm] no findings. [other structures] no findings. normal : the heart is normal in size. the mediastinal and hilar contours appear within normal limits. there is no pleural effusion or pneumothorax.'
# 分词（Tokenize）
tokens = tokenizer.tokenize(text)
# print("Tokens:", tokens)
print(len(tokens))

# 编码为 input_ids（数字形式）
# input_ids = tokenizer.encode(text, add_special_tokens=False)
# print("Input IDs:", input_ids)

# 解码回原始文本
# decoded = tokenizer.decode(input_ids)
# print("Decoded:", decoded)