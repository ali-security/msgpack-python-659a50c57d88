#!/usr/bin/env python

from pytest import raises
from msgpack import packb, unpackb, Unpacker, FormatError, StackError, OutOfData

import datetime
import sys


class DummyException(Exception):
    pass


def test_raise_on_find_unsupported_value():
    with raises(TypeError):
        packb(datetime.datetime.now())


def test_raise_from_object_hook():
    def hook(obj):
        raise DummyException

    raises(DummyException, unpackb, packb({}), object_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": "buzz"}), object_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": "buzz"}), object_pairs_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": {"buzz": "spam"}}), object_hook=hook)
    raises(
        DummyException,
        unpackb,
        packb({"fizz": {"buzz": "spam"}}),
        object_pairs_hook=hook,
    )

    up = Unpacker(object_hook=hook)

    def up_unpack(x):
        up.feed(x)
        return up.unpack()

    raises(DummyException, up_unpack, packb({}))
    raises(DummyException, up_unpack, packb({"fizz": "buzz"}))
    raises(DummyException, up_unpack, packb({"fizz": "buzz"}))
    raises(DummyException, up_unpack, packb({"fizz": {"buzz": "spam"}}))
    raises(
        DummyException,
        up_unpack,
        packb({"fizz": {"buzz": "spam"}}),
    )


def test_invalidvalue():
    incomplete = b"\xd9\x97#DL_"  # raw8 - length=0x97
    with raises(ValueError):
        unpackb(incomplete)

    with raises(OutOfData):
        unpacker = Unpacker()
        unpacker.feed(incomplete)
        unpacker.unpack()

    with raises(FormatError):
        unpackb(b"\xc1")  # (undefined tag)

    with raises(FormatError):
        unpackb(b"\x91\xc1")  # fixarray(len=1) [ (undefined tag) ]

    with raises(StackError):
        unpackb(b"\x91" * 3000)  # nested fixarray(len=1)


def test_strict_map_key():
    valid = {"unicode": 1, b"bytes": 2}
    packed = packb(valid, use_bin_type=True)
    assert valid == unpackb(packed, raw=False, strict_map_key=True)

    invalid = {42: 1}
    packed = packb(invalid, use_bin_type=True)
    with raises(ValueError):
        unpackb(packed, raw=False, strict_map_key=True)


def test_unpacker_should_not_crash_after_exception():
    up = Unpacker()  # default: strict_map_key=True
    up.feed(b"\x83\x73\xc4\x00")  # fixmap(3): int key (rejected) + empty bin8
    try:
        up.unpack()  # ValueError: int is not allowed for map key ...
    except Exception:
        pass
    up.skip()  # SIGSEGV (resumes from a corrupt parser context)


def _unpack_until(up, expected, limit=3):
    # After a failed unpack the C Unpacker resumes on the last byte it had
    # read while the pure Python one resumes after it, so allow a few values
    # before the expected one.
    for _ in range(limit):
        if up.unpack() == expected:
            return
    raise AssertionError("%r was never unpacked" % (expected,))


def test_unpacker_unpack_after_exception():
    up = Unpacker()  # default: strict_map_key=True
    up.feed(b"\x83\x73\xc4\x00")  # fixmap(3): int key (rejected) + empty bin8
    with raises(ValueError):
        up.unpack()
    up.feed(packb("sentinel"))
    _unpack_until(up, "sentinel")


def test_unpacker_after_list_hook_error_in_nested_array():
    def hook(lst):
        raise DummyException

    up = Unpacker(list_hook=hook)
    up.feed(packb([[1]]))
    with raises(DummyException):
        up.unpack()
    # Resuming the full inner array must not write past its end.
    up.feed(packb("sentinel"))
    _unpack_until(up, "sentinel")


def test_unpackb_releases_map_key_once_after_object_hook_error():
    getrefcount = getattr(sys, "getrefcount", lambda o: 3)
    captured = []

    def hook(obj):
        captured.append(obj)
        raise DummyException

    with raises(DummyException):
        unpackb(packb({b"fizz": {b"buzz": b"spam"}}), raw=True, object_hook=hook)
    assert captured == [{b"buzz": b"spam"}]
    (key,) = captured[0]
    # The inner dict owns the key once it is stored; the key must not be
    # released a second time when the failed unpack is cleaned up.
    # References: the dict, the local name and the getrefcount() argument.
    assert getrefcount(key) >= 3


def test_unpacker_skip_error_keeps_previous_objects():
    getrefcount = getattr(sys, "getrefcount", lambda o: 0)
    up = Unpacker()
    up.feed(packb([[[1]]]))
    result = up.unpack()
    inner = result[0]
    innermost = inner[0]
    before = (getrefcount(inner), getrefcount(innermost))

    up.feed(b"\x91\x91\x91\xc1")  # nested fixarray(1) x3 + undefined tag
    with raises(FormatError):
        up.skip()
    # skip() builds no objects, so the failure must not release any object
    # left over from the previous unpack().
    assert (getrefcount(inner), getrefcount(innermost)) == before
    assert result == [[[1]]]
