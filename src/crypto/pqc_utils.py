import os
import pickle
import numpy as np

import ctypes.util

# ── Try liboqs (native C, preferred) ─────────────────────────────────────────
# oqs calls sys.exit() at import time if the native liboqs DLL is missing.
# Avoid that crash by checking for the shared library BEFORE importing.
_liboqs_found = ctypes.util.find_library("oqs") is not None
if _liboqs_found:
    try:
        import oqs
    except Exception:
        oqs = None
else:
    oqs = None

# ── Try kyber-py (pure Python fallback for Windows / no native build) ─────────
try:
    from kyber_py.kyber import Kyber512 as _Kyber512
    _kyber_py_available = True
except ImportError:
    _kyber_py_available = False

# ── Dilithium2 signing ────────────────────────────────────────────────────────
try:
    from dilithium_py.dilithium import Dilithium2
except ImportError:
    Dilithium2 = None


class PQCManager:
    """
    Kyber512 KEM wrapper.
    Priority: liboqs (native) → kyber-py (pure Python) → disabled.
    """
    def __init__(self, kem_alg="Kyber512"):
        self.kem_alg  = kem_alg
        self.backend  = None   # "oqs" | "kyber_py" | None
        self._sk      = None   # stored secret key for decapsulation

        if oqs:
            self.kem     = oqs.KeyEncapsulation(kem_alg)
            self.backend = "oqs"
        elif _kyber_py_available:
            self.kem     = _Kyber512   # class with keygen / enc / dec
            self.backend = "kyber_py"
        else:
            self.kem     = None

    def generate_kem_keypair(self):
        if self.kem is None:
            raise ImportError("No KEM backend available (install kyber-py or liboqs-python).")
        if self.backend == "oqs":
            public_key = self.kem.generate_keypair()
            secret_key = self.kem.export_secret_key()
        else:  # kyber_py: Kyber512.keygen() -> (pk, sk)
            public_key, secret_key = self.kem.keygen()
        self._sk = secret_key
        return public_key, secret_key

    def encapsulate(self, public_key):
        if self.kem is None:
            raise ImportError("No KEM backend available.")
        if self.backend == "oqs":
            ciphertext, shared_secret = self.kem.encap_secret(public_key)
        else:  # kyber_py: Kyber512.encaps(pk) -> (K, c)  note: shared_secret first!
            shared_secret, ciphertext = self.kem.encaps(public_key)
        return ciphertext, shared_secret

    def decapsulate(self, ciphertext, secret_key=None):
        if self.kem is None:
            raise ImportError("No KEM backend available.")
        sk = secret_key or self._sk
        if self.backend == "oqs":
            shared_secret = self.kem.decap_secret(ciphertext)
        else:  # kyber_py: Kyber512.decaps(sk, c) -> K
            shared_secret = self.kem.decaps(sk, ciphertext)
        return shared_secret


    @staticmethod
    def serialize_weights(weights):
        return pickle.dumps(weights)

    @staticmethod
    def deserialize_weights(blob):
        return pickle.loads(blob)

    @staticmethod
    def xor_encrypt(data_bytes, key_bytes):
        key = key_bytes * (len(data_bytes) // len(key_bytes) + 1)
        return bytes([b ^ k for b, k in zip(data_bytes, key)])

    @staticmethod
    def xor_decrypt(data_bytes, key_bytes):
        return PQCManager.xor_encrypt(data_bytes, key_bytes)


class SignatureManager:
    def __init__(self):
        if Dilithium2 is None:
            raise ImportError("dilithium-py is not installed.")

    def generate_keypair(self):
        pk, sk = Dilithium2.keygen()
        return pk, sk

    def sign(self, sk, msg: bytes):
        return Dilithium2.sign(sk, msg)

    def verify(self, pk, msg: bytes, sig: bytes):
        return Dilithium2.verify(pk, msg, sig)
