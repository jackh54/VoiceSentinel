"""Network report tests. Run from processor-voicesentinel/: python -m unittest discover tests"""
import asyncio
import hashlib
import hmac
import json
import threading
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from tests.test_pool_v2 import FakeSocket, LICENSE, V1_SERVER_KEY, fresh_manager, main, make_ticket, pool_v2
from app import network_report
from app.license_verify import VerifyDecision

PLAYER_UUID = "3f2b8c1e-5d4a-4c7e-9b1a-2e6f8d0a7c11"
SECRET = "network-secret"
NETWORK = {"secret": SECRET, "url": "https://network.invalid"}


class FakeTranscriber:
    def __init__(self, transcript):
        self.transcript = transcript

    async def transcribe(self, audio):
        return self.transcript, "en"


class NetworkReportTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.statuses = [200]
        patches = [
            mock.patch.dict(main.config, {"network": NETWORK}),
            mock.patch.object(network_report, "_http_json", self.fake_http),
            mock.patch.object(network_report, "RETRY_DELAYS_SECONDS", (0, 0, 0)),
            mock.patch.object(main, "pool_transcript_append"),
            mock.patch.object(main, "pool_audit_emit"),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def fake_http(self, method, url, bearer, body, timeout, headers):
        self.calls.append({"method": method, "url": url, "bearer": bearer, "body": body, "headers": headers})
        return (self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]), None

    def run_flagged(self, transcript="bad word here", pool=True, verified=True, share=None,
                    session_id=PLAYER_UUID, words=("bad",), mute=()):
        manager = fresh_manager()
        manager.config = {**main.config, "pool_server": pool}
        manager.console_status = mock.MagicMock()
        manager._stt_semaphore = asyncio.Semaphore(1)
        manager.transcriber = FakeTranscriber(transcript)
        manager.llm_detector = None
        manager.set_client_license("c1", hashlib.sha256(LICENSE.encode()).hexdigest(), LICENSE)
        if verified:
            manager.set_network_reporting("c1", share)
        socket = FakeSocket()
        manager.active_connections["c1"] = socket

        async def go():
            await manager._process_audio_async(
                "c1", b"\x00\x00", list(words), "Steve", session_id, {"en": {"PROFANITY": list(words), "MUTE": list(mute)}})
            await asyncio.gather(*manager._network_tasks)

        with mock.patch.object(manager, "_save_recording_sync"):
            asyncio.run(go())
        return socket.sent[0]

    def test_flagged_pool_verified_reports_signed_request(self):
        reply = self.run_flagged(share=True)
        self.assertTrue(reply["flagged"])
        self.assertEqual(len(self.calls), 1)
        call = self.calls[0]
        self.assertEqual(call["url"], "https://network.invalid/api/v1/network/report")
        self.assertEqual(call["bearer"], LICENSE)
        self.assertEqual(call["headers"]["X-VS-Source"], "processor")
        self.assertEqual(
            call["headers"]["X-VS-Signature"], hmac.new(SECRET.encode(), call["body"], hashlib.sha256).hexdigest())
        body = json.loads(call["body"])
        self.assertEqual(body["clientId"], reply["network_id"])
        self.assertEqual(body["playerUuid"], PLAYER_UUID)
        self.assertEqual(body["tier"], "mild")
        self.assertEqual(body["transcript"], "bad word here")
        self.assertRegex(body["flaggedAt"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$")

    def test_transcript_only_when_shared(self):
        for share in (False, None):
            self.calls.clear()
            self.run_flagged(share=share)
            self.assertNotIn("transcript", json.loads(self.calls[0]["body"]))

    def test_not_flagged_is_not_reported(self):
        reply = self.run_flagged(transcript="hello there")
        self.assertFalse(reply["flagged"])
        self.assertNotIn("network_id", reply)
        self.assertEqual(self.calls, [])

    def test_no_report_without_pool_license_secret_or_uuid(self):
        cases = {
            "not pool": {"pool": False},
            "not verified": {"verified": False},
            "not a uuid": {"session_id": "s1"},
        }
        for name, kwargs in cases.items():
            with self.subTest(name):
                reply = self.run_flagged(**kwargs)
                self.assertTrue(reply["flagged"])
                self.assertNotIn("network_id", reply)
        with self.subTest("no secret"), mock.patch.dict(main.config, {"network": {**NETWORK, "secret": ""}}):
            self.assertNotIn("network_id", self.run_flagged())
        self.assertEqual(self.calls, [])

    def test_tier_mapping(self):
        self.assertEqual(network_report.report_tier(False, []), "mild")
        self.assertEqual(network_report.report_tier(True, ["x"]), "severe")
        self.assertEqual(network_report.report_tier(False, ["x"]), "severe")
        self.run_flagged(transcript="mute me", words=(), mute=("mute",))
        self.assertEqual(json.loads(self.calls[0]["body"])["tier"], "severe")

    def test_server_errors_are_retried_then_give_up(self):
        self.statuses = [503]
        with self.assertLogs(network_report.logger, "WARNING") as logs:
            self.run_flagged()
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(logs.output, ["WARNING:app.network_report:Network report failed HTTP 503"])

    def test_network_error_then_success_stops_retrying(self):
        self.statuses = [0, 502, 204]
        self.run_flagged()
        self.assertEqual(len(self.calls), 3)

    def test_client_errors_are_not_retried(self):
        self.statuses = [403]
        with self.assertLogs(network_report.logger, "WARNING"):
            self.run_flagged()
        self.assertEqual(len(self.calls), 1)

    def test_capability_advertised_only_when_reporting_is_configured(self):
        with mock.patch.dict(main.config, {"pool_server": True}):
            self.assertIn("network_reports_v1", main._auth_success_message()["capabilities"])
            with mock.patch.dict(main.config, {"network": {**NETWORK, "secret": ""}}):
                self.assertNotIn("network_reports_v1", main._auth_success_message()["capabilities"])
        self.assertNotIn("network_reports_v1", main._auth_success_message()["capabilities"])

    def test_only_a_literal_true_shares_the_transcript_through_auth(self):
        async def valid(license_key, fingerprint):
            return VerifyDecision(True, "valid", "api_valid")

        manager = fresh_manager()
        old_manager = main.ws_manager
        main.ws_manager = manager
        self.addCleanup(setattr, main, "ws_manager", old_manager)
        self.addCleanup(main._auth_failures.clear)
        client = TestClient(main.app)
        branches = {
            "ticket": lambda: {"ticket": make_ticket(now=pool_v2.time.time()), "protocol": 2},
            "non-ticket": lambda: {"server_key": V1_SERVER_KEY},
        }
        cases = {"true": (True, True), "false": (False, False), "missing": (None, False), "string": ("true", False)}
        for branch, auth_fields in branches.items():
            for name, (sent, shared) in cases.items():
                with self.subTest(branch=branch, share=name), \
                        mock.patch.object(main.license_verifier, "verify", valid):
                    fields = {} if sent is None else {"share_transcripts": sent}
                    with client.websocket_connect("/ws/c1") as ws:
                        ws.send_json({"type": "auth", "license_key": LICENSE, **auth_fields(), **fields})
                        self.assertEqual(ws.receive_json()["type"], "auth_success")
                        self.assertEqual(manager._network_reporting, {"c1": shared})
                    self.calls.clear()
                    self.run_flagged(share=shared)
                    self.assertEqual("transcript" in json.loads(self.calls[0]["body"]), shared)

    def hung_manager(self):
        manager = fresh_manager()
        manager.config = {**main.config, "pool_server": True}
        manager.console_status = mock.MagicMock()
        manager._stt_semaphore = asyncio.Semaphore(1)
        manager.transcriber = FakeTranscriber("bad word here")
        manager.llm_detector = None
        manager.set_client_license("c1", hashlib.sha256(LICENSE.encode()).hexdigest(), LICENSE)
        manager.set_network_reporting("c1", True)
        manager.active_connections["c1"] = FakeSocket()
        return manager

    async def flag_once(self, manager):
        await manager._process_audio_async(
            "c1", b"\x00\x00", ["bad"], "Steve", PLAYER_UUID, {"en": {"PROFANITY": ["bad"], "MUTE": []}})

    def test_hung_report_does_not_delay_reply_or_default_executor(self):
        release = threading.Event()
        threads = []

        def hung_http(method, url, bearer, body, timeout, headers):
            threads.append(threading.current_thread().name)
            release.wait(10)
            return 200, None

        manager = self.hung_manager()

        async def go():
            with mock.patch.object(network_report, "_http_json", hung_http), \
                    mock.patch.object(manager, "_save_recording_sync"):
                try:
                    await asyncio.wait_for(self.flag_once(manager), 5)
                    self.assertEqual(await asyncio.wait_for(asyncio.to_thread(lambda: "ran"), 5), "ran")
                    self.assertIn("network_id", manager.active_connections["c1"].sent[0])
                finally:
                    release.set()
                await asyncio.gather(*manager._network_tasks)

        asyncio.run(go())
        self.assertTrue(threads and all(name.startswith("network-report") for name in threads))

    def test_reports_over_the_cap_are_dropped_and_counted(self):
        release = threading.Event()

        def hung_http(method, url, bearer, body, timeout, headers):
            release.wait(10)
            return 200, None

        manager = self.hung_manager()
        before = network_report.dropped_reports

        async def go():
            with mock.patch.object(network_report, "_http_json", hung_http), \
                    mock.patch.object(main, "NETWORK_REPORTS_MAX_IN_FLIGHT", 1), \
                    mock.patch.object(network_report, "_last_drop_warning", None), \
                    mock.patch.object(main, "note_dropped_report", wraps=network_report.note_dropped_report), \
                    mock.patch.object(manager, "_save_recording_sync"):
                try:
                    await self.flag_once(manager)
                    await self.flag_once(manager)
                    await self.flag_once(manager)
                finally:
                    release.set()
                await asyncio.gather(*manager._network_tasks)

        with self.assertLogs(network_report.logger, "WARNING") as logs:
            asyncio.run(go())
        first, second, third = manager.active_connections["c1"].sent
        self.assertIn("network_id", first)
        self.assertNotIn("network_id", second)
        self.assertNotIn("network_id", third)
        self.assertEqual(network_report.dropped_reports - before, 2)
        # Two drops inside one minute produce a single warning, and it carries no secrets.
        self.assertEqual(len(logs.output), 1)
        self.assertNotIn(LICENSE, logs.output[0])

    def test_retry_sleeps_are_async_and_hold_no_executor_thread(self):
        self.statuses = [503, 503, 503, 200]
        slept = []
        loop_thread = []

        async def fake_sleep(delay):
            slept.append(delay)
            loop_thread.append(threading.current_thread() is threading.main_thread())

        with mock.patch.object(network_report, "RETRY_DELAYS_SECONDS", (1, 2, 4)), \
                mock.patch.object(network_report.asyncio, "sleep", fake_sleep):
            self.run_flagged()
        self.assertEqual(slept, [1, 2, 4])
        self.assertTrue(all(loop_thread))
        self.assertEqual(len(self.calls), 4)


class NetworkConfigTests(unittest.TestCase):
    def test_env_overrides_and_defaults(self):
        from app import config_loader
        self.assertEqual(
            config_loader.get_default_config()["network"], {"secret": "", "url": "https://cloud.pandascript.dev"})
        env = {"VS_NETWORK_SECRET": "s3", "VS_NETWORK_URL": "https://example.invalid"}
        with mock.patch.dict("os.environ", env):
            overrides, _ = config_loader._load_env_overrides()
        self.assertEqual(overrides["network"], {"secret": "s3", "url": "https://example.invalid"})

    def test_settings_come_from_config_and_default_the_url(self):
        config = {"pool_server": True, "network": {"secret": SECRET, "url": ""}}
        self.assertEqual(
            network_report.network_report_settings(config)["url"],
            "https://cloud.pandascript.dev/api/v1/network/report")
        self.assertIsNone(network_report.network_report_settings({**config, "pool_server": False}))
        self.assertIsNone(network_report.network_report_settings({"pool_server": True}))

    def test_validator(self):
        from app.config_validator import ConfigValidator
        base = {"server": {"port": 1, "server_key": "k"}, "transcription": {"model": "m"}}

        def errors(block):
            return ConfigValidator().validate({**base, "network": block})[1]

        self.assertEqual(errors({"secret": "", "url": "https://cloud.pandascript.dev"}), [])
        self.assertTrue(errors({"secret": 5}))
        self.assertTrue(errors({"url": 5}))
        self.assertTrue(errors({"url": "http://cloud.pandascript.dev"}))
        self.assertTrue(errors("https://x"))


if __name__ == "__main__":
    unittest.main()
