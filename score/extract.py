import json
import re

class Extract:

    @staticmethod
    def truncate_texts(input_texts):
        tokens = input_texts.split()
        truncated_tokens = tokens[:100]
        truncated_text = ' '.join(truncated_tokens)
        return truncated_text

    @staticmethod
    def format_sentence(text):
        # 匹配句号后面跟空格和大写字母或数字或引号，避免小数
        text = re.sub(r'(?<!\d)\. (?=[a-z])', ' . ', text.strip())
        if text.endswith('.'):
            text = text[:-1] + ' .'
        return Extract.truncate_texts(text)

    @staticmethod 
    def refs(data,needView=False):
        result = []
        for text in data:
            if "view :" in text:
                new_text = text.split(":", 1)[1].strip()
                if not needView:
                    new_text = new_text.split(". ", 1)[1].strip()
            else:
                new_text = text
            result.append(Extract.format_sentence(new_text))
        return result

    @staticmethod 
    def has_colon_or_bracket_after_normal(text):
        match = re.search(r'normal\s*:\s*(.*)', text, flags=re.IGNORECASE)
        if match:
            after_normal = match.group(1)
            return ':' in after_normal or '[' in after_normal
        return False

    #判断是否一段话最多只有一个"normal :"并且是位于最后
    @staticmethod 
    def test(data):
        for text in data:
            new_list = []
            max = -1
            flag = False
            count = len(re.findall(r'\bnormal\s*:', text, flags=re.IGNORECASE))
            if count>max:
                max = count
            if Extract.has_colon_or_bracket_after_normal(text) == True:
                flag = True
        return max,flag

    @staticmethod 
    def get_text_after_normal(text):
        match = re.search(r'normal\s*:\s*(.*)', text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return ""

    @staticmethod
    def _extract_after_label(sentence, label):
        match = re.search(rf'{label}\s*:\s*(.*)', sentence, flags=re.IGNORECASE)
        return match.group(1).strip() if match else None

    @staticmethod
    def _extract_result_sentence(sentence):
        if re.search(r'interpretation\s*:', sentence, flags=re.IGNORECASE):
            return Extract._extract_after_label(sentence, 'interpretation'), False
        if re.search(r'views\s*:', sentence, flags=re.IGNORECASE):
            return Extract._extract_after_label(sentence, 'views'), False
        view_match = re.search(r'\[view\]\s*(.+)', sentence, flags=re.IGNORECASE)
        if view_match:
            return view_match.group(1).strip(), False
        if re.search(r'normal\s*:', sentence, flags=re.IGNORECASE):
            return Extract._extract_after_label(sentence, 'normal'), True
        return None, False

    @staticmethod 
    def results(data):
        result = []
        result_add_view = True
        for text in data:
            sentences = text.split(". ")
            cleaned_sentences = []
            normal_begin = False    #当前句子出现 normal :
            for sentence in sentences:
                if result_add_view:
                    if normal_begin:
                        if "[" not in sentence and "]" not in sentence and  ":" not in sentence:
                            cleaned_sentences.append(sentence.strip())
                            continue
                        else:
                            normal_begin = False
                    extracted, is_normal = Extract._extract_result_sentence(sentence)
                    if extracted:
                        cleaned_sentences.append(extracted)
                        normal_begin = is_normal
                else:
                    cleaned_sentences.append(sentence)

            new_text = ". ".join(cleaned_sentences)

            result.append(Extract.format_sentence(new_text))
        return result