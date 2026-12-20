import minerbot.capture.sender as sender_module
from minerbot.capture.sender import NullInputSender, Win32InputSender


def test_send_chat_command_uses_scancode_and_unicode(monkeypatch):
    monkeypatch.setattr(sender_module, "IS_WINDOWS", True)
    sent, delays = [], []
    monkeypatch.setattr(Win32InputSender, "_send", staticmethod(sent.append))
    sender = Win32InputSender(sleeper=delays.append)
    sender.send_chat_command("/mina resetar")
    events = [(x.ki.wScan, x.ki.dwFlags) for x in sent]
    assert events[:2] == [(0x14, 8), (0x14, 10)]
    assert events[2:4] == [(ord("/"), 4), (ord("/"), 6)]
    assert events[-2:] == [(0x1C, 8), (0x1C, 10)]
    assert delays == [0.08, 0.03]


def test_null_sender_chat_command_is_noop():
    NullInputSender().send_chat_command("/mina resetar")
