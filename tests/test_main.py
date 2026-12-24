import json
import os
import unittest
from unittest.mock import patch

import httpx
from openai import OpenAI

os.environ["OPENAI_API_KEY"] = "test-key"
os.environ["OPENAI_BASE_URL"] = "https://openrouter.ai/api/v1"
os.environ["OPENAI_MODEL"] = "test-model"

import main


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.reply = {"answer": "A#C", "analysis": "解析"}
        self.finish_reason = "stop"
        self.status = "completed"
        self.http_status = 200
        self.http_client = httpx.Client(transport=httpx.MockTransport(self.respond))
        self.api_client = OpenAI(api_key="test", base_url="https://openrouter.ai/api/v1", http_client=self.http_client, max_retries=0)
        self.client_patch = patch.object(main, "client", self.api_client)
        self.client_patch.start()
        self.addCleanup(self.client_patch.stop)
        self.addCleanup(self.http_client.close)
        self.flask = main.app.test_client()

    def respond(self, request):
        self.requests.append((request.url.path, json.loads(request.content)))
        if self.http_status != 200:
            return httpx.Response(self.http_status, json={"error": {"message": "upstream error", "type": "invalid_request_error"}})
        content = json.dumps(self.reply, ensure_ascii=False)
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json={"id": "chat-1", "object": "chat.completion", "created": 1, "model": "test", "choices": [{"index": 0, "finish_reason": self.finish_reason, "message": {"role": "assistant", "content": content}}]})
        return httpx.Response(200, json={"id": "resp-1", "object": "response", "created_at": 1, "status": self.status, "model": "test", "output": [{"id": "msg-1", "type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": content, "annotations": []}]}]})

    def search(self, api_format, options="A. 一\nC. 三", question_type="multiple"):
        with patch.dict(os.environ, {"OPENAI_API_FORMAT": api_format}):
            return self.flask.post("/search", json={"title": "题目", "options": options, "type": question_type})

    def test_image_order_and_protocols(self):
        png = "data:image/png;base64,iVBORw0KGgo="
        images = [png, "data:image/png;base64,iVBORw0KGgoA"]
        data = dict(title="original", suggestion_title="题 [图片1]", images=images,
                    suggestion_options="A. [图片2]", type="single")
        for fmt in ("responses", "chat_completions"):
            with patch.dict(os.environ, {"OPENAI_API_FORMAT": fmt}):
                result = self.flask.post("/search", json=data).get_json()
            self.assertEqual(result["question"], "original")
            body = self.requests[-1][1]
            content = (body.get("input") or body.get("messages"))[-1]["content"]
            self.assertIn("题 [图片1]", content[0]["text"])
            self.assertIn("A. [图片2]", content[0]["text"])
            urls = [part["image_url"] for part in content[1:]]
            if fmt == "chat_completions":
                urls = [item["url"] for item in urls]
            self.assertEqual(urls, images)

    def test_image_error_does_not_log_payload(self):
        data = dict(title="private-title", suggestion_title="[图片1] private-label",
                    images=["data:image/png;base64,iVBORw0KGgo="])
        with patch.object(main, "get_chatgpt_answer", side_effect=ValueError("private-error")), \
                patch("builtins.print") as output:
            result = self.flask.post("/search", json=data)
        self.assertEqual(result.get_json()["code"], 0)
        self.assertNotIn("private-", str(output.call_args_list))

    def test_invalid_images_do_not_call_model(self):
        for images in (["https://example.org"], ["data:image/png;base64,??"],
                       ["data:image/png;base64,iVBORw0KGgo="]):
            response = self.flask.post("/search", json=dict(title="[图片2]", images=images))
            self.assertEqual(response.status_code, 400)
        self.assertFalse(self.requests)

    def test_judgement_letters_follow_the_actual_option_order(self):
        cases = [
            ("A. 错\nB. 对", "B", "对"),
            ("A. 错\nB. 对", "A", "错"),
            ("A. 对\nB. 错", "B", "错"),
            ("A. 对\nB. 错", "A", "对"),
            ("A. 错\nB. 对", "B. 对", "对"),
            ("A. 对\nB. 错", "正确", "对"),
            ("A. 对\nB. 错", "false", "错"),
        ]
        for options, answer, expected in cases:
            with self.subTest(options=options, answer=answer):
                self.reply["answer"] = answer
                data = self.search("chat_completions", options, "judgement").get_json()
                self.assertEqual(data["code"], 1)
                self.assertEqual(data["answer"], expected)

    def test_judgement_unmapped_or_conflicting_letter_is_not_guessed(self):
        for options, answer in [("对\n错", "B"), ("A. 对\nB. 错", "B. 对"), ("A. 对\nA. 错", "A")]:
            with self.subTest(options=options, answer=answer):
                self.reply["answer"] = answer
                data = self.search("responses", options, "judgement").get_json()
                self.assertEqual(data["code"], 0)
                self.assertNotIn("answer", data)

    def test_chat_schema_and_response(self):
        response = self.search("chat_completions")
        self.assertEqual(response.get_json()["answer"], "A#C")
        path, body = self.requests[0]
        self.assertTrue(path.endswith("/chat/completions"))
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertTrue(body["response_format"]["json_schema"]["strict"])
        self.assertTrue(body["provider"]["require_parameters"])

    def test_responses_schema_and_response(self):
        response = self.search("responses")
        self.assertEqual(response.get_json()["answer"], "A#C")
        path, body = self.requests[0]
        self.assertTrue(path.endswith("/responses"))
        self.assertEqual(body["text"]["format"]["type"], "json_schema")
        self.assertTrue(body["text"]["format"]["strict"])
        self.assertTrue(body["provider"]["require_parameters"])

    def test_invalid_answer_is_not_reported_as_success(self):
        for answer in (None, " ", ["A", "C"]):
            with self.subTest(answer=answer):
                self.reply["answer"] = answer
                response = self.search("chat_completions")
                self.assertEqual(response.get_json()["code"], 0)
                self.assertNotIn("answer", response.get_json())

    def test_incomplete_response_is_not_reported_as_success(self):
        self.finish_reason = "length"
        self.assertEqual(self.search("chat_completions").get_json()["code"], 0)
        self.status = "incomplete"
        self.assertEqual(self.search("responses").get_json()["code"], 0)

    def test_invalid_request_and_format(self):
        self.assertEqual(self.flask.post("/search", json=[]).status_code, 400)
        self.assertEqual(self.search("unsupported").get_json()["code"], 0)
        self.assertEqual(self.requests, [])

    def test_upstream_failure_is_visible_without_fake_answer(self):
        self.http_status = 400
        response = self.search("chat_completions")
        data = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["code"], 0)
        self.assertIn(data["request_id"], data["msg"])
        self.assertNotIn("answer", data)


if __name__ == "__main__":
    unittest.main()
