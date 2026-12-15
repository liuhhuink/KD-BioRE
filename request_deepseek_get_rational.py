#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project ：KD-BioRE05 
@File    ：request_deepseek_get_rational.py
@IDE     ：PyCharm 
@Author  ：JEatC
@Date    ：2025/5/20 20:03 
"""
from utils import *
from openai import OpenAI

# 初始化OpenAI客户端
client = OpenAI(
    # 请用知识引擎原子能力API Key将下行替换为：api_key="sk-xxx",
    api_key="sk-09IfmX7mg7MJQg0U0OOM8AVXBrGC7Um887xvdb4H3Tbn16sQ",
    # 如何获取API Key：https://cloud.tencent.com/document/product/1772/115970
    base_url="https://api.lkeap.cloud.tencent.com/v1",
)


# ##
def deepseek_request(message):
    reasoning_content = ""  # 定义完整思考过程
    answer_content = ""  # 定义完整回复
    is_answering = False  # 判断是否结束思考过程并开始回复

    # 创建聊天完成请求
    stream = client.chat.completions.create(
        # model="deepseek-r1",  # 此处以 deepseek-v3 为例，可按需更换模型名称
        model="deepseek-v3",  # 此处以 deepseek-v3 为例，可按需更换模型名称
        messages=[
            {"role": "user", "content": message}
        ],
        stream=True
        # max_tokens=512
    )

    print("\n" + "=" * 20 + "思考过程" + "=" * 20 + "\n")

    for chunk in stream:
        # 处理usage信息
        if not getattr(chunk, 'choices', None):
            print("\n" + "=" * 20 + "Token 使用情况" + "=" * 20 + "\n")
            print(chunk.usage)
            continue

        delta = chunk.choices[0].delta

        # 处理空内容情况
        if not getattr(delta, 'reasoning_content', None) and not getattr(delta, 'content', None):
            continue

        # 处理开始回答的情况
        if not getattr(delta, 'reasoning_content', None) and not is_answering:
            print("\n" + "=" * 20 + "完整回复" + "=" * 20 + "\n")
            is_answering = True

        # 处理思考过程
        if getattr(delta, 'reasoning_content', None):
            print(delta.reasoning_content, end='', flush=True)
            reasoning_content += delta.reasoning_content
        # 处理回复内容
        elif getattr(delta, 'content', None):
            print(delta.content, end='', flush=True)
            answer_content += delta.content
    return reasoning_content, answer_content


if __name__ == '__main__':
    src_file_path = r'../data/MCDRCorpus/train_select_request_deepseek.json'
    save_file_path = r'../data/MCDRCorpus/train_select_request_deepseek_result.json'
    save_data = []
    json_data = load_json_data_base(src_file_path)
    num = 0
    for obj in json_data:
        num += 1
        message = obj['request']
        reasoning_content, answer = deepseek_request(message)
        tmp = {}
        tmp['id'] = obj['id']
        tmp['sentence'] = obj['sentence']
        tmp['relation'] = obj['relation']
        tmp['request'] = obj['request']
        tmp['think'] = reasoning_content
        tmp['result'] = answer
        save_data.append(tmp)
        if num % 10 == 0:
            with open(save_file_path, 'w', encoding='utf-8') as save_f:
                json.dump(save_data, save_f, ensure_ascii=False, indent=4)
                save_f.close()
    with open(save_file_path, 'w', encoding='utf-8') as save_f:
        json.dump(save_data, save_f, ensure_ascii=False, indent=4)
        save_f.close()
