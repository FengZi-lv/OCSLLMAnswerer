import os
import json
import re
import time
import uuid
from datetime import datetime
from urllib.parse import urlparse
from flask import Flask, request, jsonify
from openai import OpenAI
from dotenv import load_dotenv
from colorama import init, Fore, Style

# 初始化 colorama
init(autoreset=True)

# 加载环境变量
load_dotenv()

app = Flask(__name__)

# 配置 OpenAI 客户端
api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")

if not api_key:
    print(Fore.RED + "Warning: OPENAI_API_KEY is not set in environment variables.")

client = OpenAI(
    api_key=api_key,
    base_url=base_url if base_url else None,
    timeout=float(os.getenv("OPENAI_TIMEOUT_SECONDS", "50")),
    max_retries=0,
)

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "analysis": {"type": "string"},
    },
    "required": ["answer", "analysis"],
    "additionalProperties": False,
}


def log_info(msg):
    print(
        f"{Fore.CYAN}[INFO] {datetime.now().strftime('%H:%M:%S')} {Style.RESET_ALL}{msg}")


def log_success(msg):
    print(
        f"{Fore.GREEN}[SUCCESS] {datetime.now().strftime('%H:%M:%S')} {Style.RESET_ALL}{msg}")


def log_error(msg):
    print(
        f"{Fore.RED}[ERROR] {datetime.now().strftime('%H:%M:%S')} {Style.RESET_ALL}{msg}")


def log_request(title, options, q_type):
    print(
        f"\n{Fore.YELLOW}新的请求 [{datetime.now().strftime('%H:%M:%S')}] {Style.RESET_ALL}")
    print(f"{Fore.BLUE}题目:{Style.RESET_ALL} {title}")
    print(f"{Fore.BLUE}类型:{Style.RESET_ALL} {q_type}")
    if options:
        print(f"{Fore.BLUE}选项:{Style.RESET_ALL} \n{options.strip()}")


def log_response(request_id, answer, analysis):
    log_info(f"请求 {request_id} 的模型结果:")
    print(f"{Fore.MAGENTA}答案:{Style.RESET_ALL} {answer}")
    print(f"{Fore.MAGENTA}解析:{Style.RESET_ALL} {analysis}")


# 题型映射
TYPE_MAPPING = {
    "single": "单选题",
    "multiple": "多选题",
    "judgement": "判断题",
    "completion": "填空题",
    "unknown": "未知类型"
}

JUDGEMENT_VALUES = {
    **{word: "对" for word in ("是", "对", "正确", "确定", "√", "对的", "是的", "正确的", "true", "t", "yes", "1")},
    **{word: "错" for word in ("非", "否", "错", "错误", "×", "x", "错的", "不对", "不正确的", "不正确", "不是", "不是的", "false", "f", "no", "0")},
}


def normalize_judgement_answer(answer, options):
    """将判断题答案转换为 OCS 可识别的“对”或“错”。"""
    labels = {}
    for line in options.splitlines():
        match = re.fullmatch(r"\s*([A-Za-z])\s*[.．、:：)）]\s*(.*?)\s*", line)
        if match:
            label = match.group(1).upper()
            value = JUDGEMENT_VALUES.get(match.group(2).strip().lower())
            if label in labels:
                raise ValueError(f"判断题选项 {label} 重复")
            labels[label] = value

    answer = answer.strip()
    label_match = re.fullmatch(r"([A-Za-z])(?:\s*[.．、:：)）]\s*(.*))?", answer)
    if label_match:
        label = label_match.group(1).upper()
        if label in labels:
            value = labels[label]
            text = label_match.group(2)
            if value is None or (text and JUDGEMENT_VALUES.get(text.strip().lower()) != value):
                raise ValueError(f"判断题答案 {answer} 与选项不匹配")
            return value

    value = JUDGEMENT_VALUES.get(answer.lower())
    if value is not None:
        return value
    raise ValueError(f"无法将判断题答案 {answer} 对应到对或错")


def get_chatgpt_answer(title, options, original_type):
    """
    调用 ChatGPT 获取答案
    """
    # 转换题型为中文
    question_type = TYPE_MAPPING.get(original_type, original_type)

    # 根据题型生成特定指令
    special_instruction = ""
    if original_type == "multiple":
        special_instruction = "重要提示：这是一道【多选题】，请务必仔细分析所有选项，选出所有正确的答案，并严格用 '#' 号分隔（例如：A#C#D）。不要漏选！"
    elif original_type == "completion":
        special_instruction = "重要提示：这是一道【填空题】，请直接输出最准确的填空内容，不要输出选项字母。"
    elif original_type == "judgement":
        special_instruction = "重要提示：这是一道【判断题】，answer 只能填写‘对’或‘错’，不要输出选项字母。"

    # 简单的 Prompt，不做过多修饰，保持核心逻辑
    prompt = f"""
你是一个专业的学术助教。请仔细阅读题目和选项，选出最正确的答案。

题目: {title}
选项: {options}
题目类型: {question_type}
{special_instruction}

answer 填写最准确的答案，多选答案使用 # 分隔；analysis 填写简短解析。
"""
    messages = [
        {"role": "system", "content": "你是一个专业的做题助手。"},
        {"role": "user", "content": prompt},
    ]
    model = os.getenv("OPENAI_MODEL", "").strip()
    if not model:
        raise ValueError("请设置 OPENAI_MODEL")
    api_format = os.getenv("OPENAI_API_FORMAT", "chat_completions").strip().lower()
    # OpenRouter 默认可能将请求路由到不支持部分参数的上游。
    provider_options = (
        {"extra_body": {"provider": {"require_parameters": True}}}
        if base_url and urlparse(base_url).hostname == "openrouter.ai" else {}
    )
    if api_format == "chat_completions":
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "question_answer",
                    "strict": True,
                    "schema": ANSWER_SCHEMA,
                },
            },
            **provider_options,
        )
        if not response.choices:
            raise ValueError("模型未返回候选结果")
        choice = response.choices[0]
        if choice.finish_reason != "stop":
            raise ValueError(f"模型回答未正常完成: {choice.finish_reason}")
        content = choice.message.content
    elif api_format == "responses":
        response = client.responses.create(
            model=model,
            input=messages,
            text={"format": {
                "type": "json_schema",
                "name": "question_answer",
                "strict": True,
                "schema": ANSWER_SCHEMA,
            }},
            **provider_options,
        )
        if response.status != "completed":
            raise ValueError(f"模型回答未正常完成: {response.status}")
        content = response.output_text
    else:
        raise ValueError("OPENAI_API_FORMAT 必须是 chat_completions 或 responses")

    if not isinstance(content, str) or not content.strip():
        raise ValueError("模型未返回文本答案，可能拒绝回答")
    result = json.loads(content)
    if not isinstance(result, dict):
        raise ValueError("模型返回的结果不是 JSON 对象")
    answer = result.get("answer")
    analysis = result.get("analysis")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("模型返回的 answer 必须是非空字符串")
    if not isinstance(analysis, str):
        raise ValueError("模型返回的 analysis 必须是字符串")
    answer = answer.strip()
    if original_type == "judgement":
        answer = normalize_judgement_answer(answer, options)
    return {"answer": answer, "analysis": analysis.strip()}


@app.route('/', methods=['GET', 'HEAD'])
def index():
    return jsonify({"code": 1, "msg": "OCS ChatGPT Server is running"}), 200


@app.route('/search', methods=['POST'])
def search_answer():
    started = time.monotonic()
    request_id = uuid.uuid4().hex[:8]
    try:
        data = request.get_json(force=True, silent=True)
        if not isinstance(data, dict):
            return jsonify({"code": 0, "msg": "请求数据必须是 JSON 对象"}), 400

        title = data.get('title', '')
        options = data.get('options', '')
        q_type = data.get('type', 'Unknown')

        if not isinstance(title, str) or not title.strip():
            return jsonify({"code": 0, "msg": "题目为空或格式错误"}), 400
        if not isinstance(options, str) or not isinstance(q_type, str):
            return jsonify({"code": 0, "msg": "选项和题目类型必须是字符串"}), 400
        if options:
            # 清理选项：去除每一行的前后空格，并过滤掉空行，重新组合
            options = "\n".join([line.strip()
                                for line in options.split('\n') if line.strip()])

        # 获取中文题型名称用于日志显示
        display_type = TYPE_MAPPING.get(q_type, q_type)
        log_request(title, options, display_type)
        log_info(f"请求 {request_id} 开始，API 格式: {os.getenv('OPENAI_API_FORMAT', 'chat_completions')}")

        result = get_chatgpt_answer(title, options, q_type)

        answer = result["answer"]
        analysis = result["analysis"]

        log_response(request_id, answer, analysis)
        response = jsonify({
            "code": 1,
            "question": title,
            "answer": answer,
            "analysis": analysis
        })
        log_info(f"请求 {request_id} 已准备响应，耗时 {time.monotonic() - started:.1f} 秒")
        return response

    except Exception as e:
        log_error(f"请求 {request_id} 失败，耗时 {time.monotonic() - started:.1f} 秒: {type(e).__name__}: {e}")
        # 使用 HTTP 200 让 OCS 的 handler 能读取业务错误，而不是把错误当作答案。
        return jsonify({"code": 0, "msg": f"模型调用或结果解析失败，请检查服务端日志（请求 {request_id}）", "request_id": request_id})


if __name__ == '__main__':
    log_info(f"服务启动在 http://0.0.0.0:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)
