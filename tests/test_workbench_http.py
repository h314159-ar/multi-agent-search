"""Exercise real HTTP routing, isolation and offline operation on an ephemeral port."""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import os
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.parse import urlencode

import multi_agent
from showcase import Handler, ThreadingHTTPServer


class WorkbenchHTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def fetch(self, path, question=None, dataset="books", allowed=True):
        port = self.server.server_port
        with_connection = HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            headers = {"Origin": f"http://localhost:{port}" if allowed else "https://example.org"}
            data = urlencode({"question":question, "dataset":dataset}) if question else None
            with_connection.request("POST" if data else "GET", path, data, headers)
            response = with_connection.getresponse()
            return response.status, response.read().decode("utf-8")
        finally:
            with_connection.close()

    def test_switch_and_experiment_filter(self):
        for task in ["overview", "ranking", "clusters", "rules"]:
            status, page = self.fetch(f"/?dataset=books&task={task}")
            self.assertEqual(status, 200)
            self.assertIn("/ask?dataset=books", page)
        self.assertIn("通过率", self.fetch("/experiments?suite=full&outcome=fail")[1])
        self.assertEqual(self.fetch("/?dataset=missing")[0], 400)

    def test_parallel_dataset_answers(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(lambda ds: self.fetch("/ask","数据集的基本特征",ds),
                                      ["books","movielens"]))
        for (status, page), expected in zip(responses, ["42","100836"]):
            self.assertEqual(status, 200)
            self.assertIn("数据库直查", page)
            self.assertIn(expected, page)
        self.assertNotIn("100836", responses[0][1])
        self.assertIn("并列最高", self.fetch("/ask","评分最高的图书")[1])

    def test_missing_key_and_origin(self):
        with patch.dict(os.environ, clear=True):
            multi_agent.llm.client.cache_clear()
            self.assertIn("模型密钥未配置", self.fetch("/ask", "解释用户评价偏好")[1])
        self.assertEqual(self.fetch("/ask", "数据概览", allowed=False)[0], 403)

    def test_only_one_read_query(self):
        for sql in ["BEGIN TRANSACTION", "SELECT 1; SELECT 2"]:
            self.assertEqual(multi_agent.run_sql_result(sql).status, "error")
