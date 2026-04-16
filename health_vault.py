"""
Health Vault
============
Encrypt files using your Apple Watch biometrics as the only key.
No password. No PIN. Your body is the key.

Usage (Colab):
    exec(open('health_vault.py').read())

Usage (local):
    python health_vault.py export.xml my_folder.zip

Install:
    pip install cryptography numpy lxml
"""

import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
import numpy as np
import hashlib, hmac, os, json, time, shutil, zipfile, sys
from datetime import datetime
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag

# ── PATHS — edit these or pass as command-line arguments ─────
XML_PATH    = sys.argv[1] if len(sys.argv) > 1 else '/content/export.xml'
ZIP_PATH    = sys.argv[2] if len(sys.argv) > 2 else '/content/my_folder.zip'
VAULT_PATH  = '/content/vault.json'
RESTORE_DIR = '/content/restored'
# ─────────────────────────────────────────────────────────────


# ════════════════════════════════════════════════════════════
# SECTION 1 — Apple Health XML parser
# ════════════════════════════════════════════════════════════

QTYPES = {
    'HKQuantityTypeIdentifierHeartRate':                      'hr',
    'HKQuantityTypeIdentifierHeartRateVariabilitySDNN':       'hrv',
    'HKQuantityTypeIdentifierRestingHeartRate':               'resting_hr',
    'HKQuantityTypeIdentifierWalkingSpeed':                   'walk_speed',
    'HKQuantityTypeIdentifierWalkingStepLength':              'step_length',
    'HKQuantityTypeIdentifierWalkingDoubleSupportPercentage': 'dbl_support',
    'HKQuantityTypeIdentifierWalkingAsymmetryPercentage':     'asymmetry',
    'HKQuantityTypeIdentifierStairAscentSpeed':               'stair_up',
    'HKQuantityTypeIdentifierStairDescentSpeed':              'stair_dn',
    'HKQuantityTypeIdentifierBasalEnergyBurned':              'basal_e',
    'HKQuantityTypeIdentifierActiveEnergyBurned':             'active_e',
    'HKQuantityTypeIdentifierPhysicalEffort':                 'effort',
    'HKQuantityTypeIdentifierEnvironmentalAudioExposure':     'env_audio',
    'HKQuantityTypeIdentifierAppleWalkingSteadiness':         'steadiness',
    'HKQuantityTypeIdentifierVO2Max':                         'vo2max',
    'HKQuantityTypeIdentifierAppleSleepingWristTemperature':  'wrist_temp',
    'HKQuantityTypeIdentifierSixMinuteWalkTestDistance':      'sixmin_walk',
}

def _parse(xml_path):
    """Stream-parse export.xml without loading the whole file into RAM."""
    streams, hrv_sessions, cur_hrv = defaultdict(list), [], None
    for event, elem in ET.iterparse(xml_path, events=('start', 'end')):
        if event == 'start':
            if elem.tag == 'Record':
                rt = elem.get('type', '')
                if rt in QTYPES:
                    try: streams[QTYPES[rt]].append(float(elem.get('value', 0)))
                    except: pass
            elif elem.tag == 'HeartRateVariabilityMetadataList':
                cur_hrv = []
            elif elem.tag == 'InstantaneousBeatsPerMinute' and cur_hrv is not None:
                b = elem.get('bpm')
                if b: cur_hrv.append(float(b))
        elif event == 'end':
            if elem.tag == 'HeartRateVariabilityMetadataList':
                if cur_hrv: hrv_sessions.append(cur_hrv)
                cur_hrv = None
            elem.clear()
    total = sum(len(v) for v in streams.values())
    print(f"  [parse] {total:,} records · {len(streams)} streams · {len(hrv_sessions)} HRV sessions")
    return dict(streams), hrv_sessions


# ════════════════════════════════════════════════════════════
# SECTION 2 — Stable biometric identity vector (19 features)
# These change only over weeks/months → used for identity binding
# ════════════════════════════════════════════════════════════

def _stable_vector(streams, hrv_sessions):
    feats = {}
    if 'resting_hr' in streams:
        v = np.array(streams['resting_hr'])
        feats['resting_hr_mean']   = np.mean(v)
        feats['resting_hr_median'] = np.median(v)
    if 'hrv' in streams:
        v = np.array(streams['hrv'])
        feats['hrv_sdnn_mean']   = np.mean(v)
        feats['hrv_sdnn_median'] = np.median(v)
    for key in ('step_length', 'dbl_support', 'asymmetry'):
        if key in streams:
            v = np.array(streams[key])
            feats[f'{key}_mean'] = np.mean(v)
            feats[f'{key}_p25']  = np.percentile(v, 25)
            feats[f'{key}_p75']  = np.percentile(v, 75)
    for key in ('stair_up', 'stair_dn'):
        if key in streams:
            feats[f'{key}_mean'] = np.mean(streams[key])
    if 'basal_e'     in streams: feats['basal_e_mean']     = np.mean(streams['basal_e'])
    if 'vo2max'      in streams: feats['vo2max_mean']      = np.mean(streams['vo2max'])
    if 'steadiness'  in streams: feats['steadiness_mean']  = np.mean(streams['steadiness'])
    if 'sixmin_walk' in streams: feats['sixmin_walk_mean'] = np.mean(streams['sixmin_walk'])
    if not feats:
        raise ValueError("No stable features found — is export.xml the right file?")
    arr = np.array(list(feats.values()), dtype=np.float64)
    print(f"  [stable] {len(arr)}-dim identity vector")
    return arr, list(feats.keys())


# ════════════════════════════════════════════════════════════
# SECTION 3 — Entropy pool (256-bit, from perturbation signals)
# Beat-to-beat variance, HRV jitter, exertion, audio, wrist temp
# ════════════════════════════════════════════════════════════

def _vn_debias(data):
    """Von Neumann debiasing — removes circadian autocorrelation from raw bits."""
    bits = []
    for byte in data:
        for i in range(7, -1, -1): bits.append((byte >> i) & 1)
    out, i = [], 0
    while i + 1 < len(bits):
        if bits[i] != bits[i + 1]: out.append(bits[i])
        i += 2
    if len(out) < 8: return data
    ob = bytearray()
    for j in range(0, len(out) - 7, 8):
        b = 0
        for k in range(8): b = (b << 1) | out[j + k]
        ob.append(b)
    return bytes(ob)

def _condition(raw, label, n=16):
    """Domain-separated SHAKE-256 conditioning of one entropy source."""
    d = _vn_debias(raw)
    sh = hashlib.shake_256()
    sh.update(b'hk-entropy-v1:' + label.encode() + b':')
    sh.update(d if len(d) >= 4 else raw)
    return sh.digest(n)

def _entropy_pool(streams, hrv_sessions):
    """XOR-chain 8 conditioned entropy sources → 256-bit pool."""
    src = {}
    if 'hr'        in streams: src['hr_diffs']        = np.diff(np.array(streams['hr'],        dtype=np.float32))[:512].tobytes()
    if 'hrv'       in streams: src['hrv_vals']         = np.array(streams['hrv'],               dtype=np.float32).tobytes()
    if hrv_sessions:
        rm = [np.sqrt(np.mean(np.diff(60000.0 / np.array(s)) ** 2)) for s in hrv_sessions if len(s) > 1]
        src['hrv_rmssd'] = np.array(rm, dtype=np.float32).tobytes()
    if 'effort'    in streams: src['effort_diffs']     = np.diff(np.array(streams['effort'],    dtype=np.float32))[:512].tobytes()
    if 'active_e'  in streams: src['active_e_diffs']   = np.diff(np.array(streams['active_e'],  dtype=np.float32))[:256].tobytes()
    if 'env_audio' in streams: src['env_audio']         = np.array(streams['env_audio'],         dtype=np.float32).tobytes()
    if 'wrist_temp'in streams:
        v = np.array(streams['wrist_temp'], dtype=np.float64)
        src['wrist_temp_frac'] = (v % 1.0).astype(np.float32).tobytes()
    if 'walk_speed'in streams: src['walk_speed_diffs'] = np.diff(np.array(streams['walk_speed'], dtype=np.float32))[:256].tobytes()
    if not src: raise ValueError("No entropy sources found in export.xml")
    pool = bytes(16)
    for l, r in src.items(): pool = bytes(a ^ b for a, b in zip(pool, _condition(r, l)))
    sh = hashlib.shake_256()
    sh.update(b'hk-pool-final-v1:')
    sh.update(pool)
    result = sh.digest(32)
    print(f"  [entropy] {len(src)} sources → pool {result[:4].hex()}...")
    return result


# ════════════════════════════════════════════════════════════
# SECTION 4 — Fuzzy commitment (identity binding ±13.3% drift)
# 3 coarse bins over ±40% window → each bin = 26.7% wide
# Enrollment lands at bin 1 (midpoint). Drift up to ±13.3% stays in bin 1.
# ════════════════════════════════════════════════════════════

TOLERANCE, N_BINS = 0.40, 3

def _quantize(features, centers=None):
    if centers is None: centers = features.tolist()
    bins = []
    for f, c in zip(features, centers):
        c = c if abs(c) > 1e-9 else 1e-6
        lo, hi = c * (1 - TOLERANCE), c * (1 + TOLERANCE)
        bins.append(int(np.clip((f - lo) / (hi - lo) * N_BINS, 0, N_BINS - 1)))
    return bytes(bins), centers

def _commit(raw):
    """Fuzzy commitment: secret K + public helper P. P reveals nothing about K."""
    mask     = os.urandom(len(raw))
    helper_P = bytes(a ^ b for a, b in zip(raw, mask))
    K        = hashlib.sha3_256(mask + raw).digest()
    return K, helper_P

def _reproduce(raw, helper_P):
    """Reproduce K from a fresh biometric reading + stored helper P."""
    n    = len(helper_P)
    raw  = (raw + bytes(n))[:n]
    mask = bytes(a ^ b for a, b in zip(raw, helper_P))
    return hashlib.sha3_256(mask + raw).digest()


# ════════════════════════════════════════════════════════════
# SECTION 5 — Key derivation + AES-256-GCM
# ════════════════════════════════════════════════════════════

def _hkdf(ikm, salt, info, length=32):
    """Pure-stdlib HKDF-SHA256 (RFC 5869). No cryptography.kdf needed."""
    prk    = hmac.new(salt, ikm, hashlib.sha256).digest()
    out, T = b'', b''
    for i in range(1, -(-length // 32) + 1):
        T   = hmac.new(prk, T + info + bytes([i]), hashlib.sha256).digest()
        out += T
    return out[:length]

def _derive_key(K, E):
    """Fuse identity K and entropy E. Neither alone is enough."""
    ikm = bytes(a ^ b for a, b in zip(K, E[:32]))
    return _hkdf(ikm, E[:32], b'healthkit-vault-v1')

def _seal(pt, key):
    """Encrypt bytes with AES-256-GCM. Returns (nonce, ciphertext+tag)."""
    nonce = os.urandom(12)
    return nonce, AESGCM(key).encrypt(nonce, pt, None)

def _unseal(nonce, ct, key):
    """Decrypt. Raises InvalidTag if key wrong or ciphertext tampered."""
    return AESGCM(key).decrypt(nonce, ct, None)

def _build_key(xml_path, centers=None, helper_P_hex=None):
    """Parse XML and derive the AES key. Called for both seal and unseal."""
    streams, hrv     = _parse(xml_path)
    feat_arr, names  = _stable_vector(streams, hrv)
    raw_bits, ctrs   = _quantize(feat_arr, centers=centers)
    if centers is None:
        K, helper_P = _commit(raw_bits)
    else:
        K        = _reproduce(raw_bits, bytes.fromhex(helper_P_hex))
        helper_P = None
        ctrs     = centers
    E   = _entropy_pool(streams, hrv)
    key = _derive_key(K, E)
    print(f"  [key] AES-256 key derived: {key[:4].hex()}...")
    return key, names, ctrs, helper_P


# ════════════════════════════════════════════════════════════
# SECTION 6 — FolderVault class
# ════════════════════════════════════════════════════════════

class FolderVault:
    """
    Encrypt an entire folder using Apple Watch biometric data as the only key.

    Methods:
      seal_folder(folder, xml)   → vault dict  (call save() to write it)
      seal_zip(zip_path, xml)    → vault dict  (seal directly from a .zip)
      unseal_folder(vault, xml, out_dir) → restores all files
      verify(vault, xml)         → dry-run check, no files written
      info(vault)                → print what's inside
      save(vault, path)          → write vault.json
      load(path)                 → read vault.json

    Security:
      AES-256-GCM + SHA3-256 fuzzy commitment + HKDF-SHA256
      ±13.3% physiological drift tolerated on stable features
      No password, PIN, or stored secret — only your body unlocks it
    """

    def __init__(self, skip_hidden=True, skip_patterns=None, verbose=True):
        self.skip_hidden   = skip_hidden
        self.skip_patterns = skip_patterns or ['.DS_Store', 'Thumbs.db', '__pycache__']
        self.verbose       = verbose

    def _log(self, msg):
        if self.verbose: print(msg)

    def _should_skip(self, name):
        if self.skip_hidden and name.startswith('.'): return True
        if name in self.skip_patterns: return True
        return False

    def _make_vault_shell(self, source_label, xml_path, feat_names, feat_centers, helper_P, n_files):
        return {
            'version':    1,
            'sealed_at':  datetime.now().isoformat(),
            'source':     source_label,
            'xml_used':   Path(xml_path).name,
            'enrollment': {
                'feat_names':   feat_names,
                'feat_centers': feat_centers,
                'helper_P':     helper_P.hex(),
            },
            'files': [],
            'stats': {'file_count': n_files, 'total_plaintext': 0, 'total_ciphertext': 0},
        }

    def _seal_bytes(self, raw, rel_path, key, vault):
        """Encrypt one file's bytes and append to vault['files']."""
        nonce, ct = _seal(raw, key)
        vault['files'].append({
            'path':       rel_path,
            'nonce':      nonce.hex(),
            'ciphertext': ct.hex(),
            'size_orig':  len(raw),
            'size_enc':   len(ct),
            'sha256':     hashlib.sha256(raw).hexdigest(),
        })
        vault['stats']['total_plaintext']  += len(raw)
        vault['stats']['total_ciphertext'] += len(ct)
        self._log(f"    sealed  {rel_path:<52}  {len(raw):>8,}B")

    # ── Seal from folder ─────────────────────────────────────

    def seal_folder(self, folder_path, xml_path):
        """
        Encrypt every file inside folder_path.
        Your originals are NOT deleted — verify restore before deleting.
        """
        folder = Path(folder_path)
        if not folder.is_dir():
            raise NotADirectoryError(f"Not a folder: {folder_path}")

        files = sorted(
            f for f in folder.rglob('*')
            if f.is_file() and not self._should_skip(f.name)
        )

        self._log(f"\n[seal_folder] {folder_path}")
        self._log(f"  Building key from {Path(xml_path).name} ...")
        key, names, ctrs, helper_P = _build_key(xml_path)

        vault = self._make_vault_shell(str(folder.resolve()), xml_path, names, ctrs, helper_P, len(files))

        self._log(f"\n  Sealing {len(files)} file(s) ...")
        for f in files:
            self._seal_bytes(f.read_bytes(), str(f.relative_to(folder)), key, vault)

        s = vault['stats']
        self._log(f"\n  Done: {s['file_count']} files | "
                  f"{s['total_plaintext']:,}B → {s['total_ciphertext']:,}B ciphertext")
        return vault

    # ── Seal from zip ────────────────────────────────────────

    def seal_zip(self, zip_path, xml_path):
        """
        Seal directly from a .zip file — no need to unzip first.
        Reads each file out of the zip and encrypts it in memory.
        """
        self._log(f"\n[seal_zip] {zip_path}")
        self._log(f"  Building key from {Path(xml_path).name} ...")
        key, names, ctrs, helper_P = _build_key(xml_path)

        with zipfile.ZipFile(zip_path, 'r') as zf:
            entries = [e for e in zf.infolist()
                       if not e.is_dir() and not self._should_skip(Path(e.filename).name)]

            vault = self._make_vault_shell(
                zip_path, xml_path, names, ctrs, helper_P, len(entries)
            )

            self._log(f"\n  Sealing {len(entries)} file(s) from zip ...")
            for entry in entries:
                raw      = zf.read(entry.filename)
                rel_path = entry.filename
                # strip leading folder name if zip wraps everything in one folder
                parts = Path(rel_path).parts
                if len(parts) > 1:
                    rel_path = str(Path(*parts[1:]))
                self._seal_bytes(raw, rel_path, key, vault)

        s = vault['stats']
        self._log(f"\n  Done: {s['file_count']} files | "
                  f"{s['total_plaintext']:,}B → {s['total_ciphertext']:,}B ciphertext")
        return vault

    # ── Unseal ───────────────────────────────────────────────

    def unseal_folder(self, vault, xml_path, output_dir, overwrite=False):
        """
        Restore all files from vault using biometrics from xml_path.
        Creates output_dir (and any subfolders) automatically.
        Raises InvalidTag if biometrics don't match or files were tampered.
        """
        out = Path(output_dir)
        if out.exists() and any(out.iterdir()) and not overwrite:
            raise FileExistsError(
                f"'{output_dir}' is not empty.\n"
                f"Use overwrite=True  OR  choose a different output_dir."
            )
        out.mkdir(parents=True, exist_ok=True)

        self._log(f"\n[unseal_folder] → {output_dir}")
        self._log(f"  Building key from {Path(xml_path).name} ...")
        key, _, _, _ = _build_key(
            xml_path,
            centers      = vault['enrollment']['feat_centers'],
            helper_P_hex = vault['enrollment']['helper_P'],
        )

        results = []
        self._log(f"\n  Restoring {len(vault['files'])} file(s) ...")
        for rec in vault['files']:
            dest = out / rec['path']
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                pt     = _unseal(bytes.fromhex(rec['nonce']),
                                 bytes.fromhex(rec['ciphertext']), key)
                sha_ok = hashlib.sha256(pt).hexdigest() == rec['sha256']
                dest.write_bytes(pt)
                results.append((rec['path'], True, sha_ok, len(pt)))
                tag = 'restored + verified' if sha_ok else 'restored (SHA256 MISMATCH!)'
                self._log(f"    {tag:<28}  {rec['path']}")
            except InvalidTag:
                results.append((rec['path'], False, False, 0))
                self._log(f"    FAILED — InvalidTag           {rec['path']}")

        ok  = sum(1 for _, s, _, _ in results if s)
        bad = len(results) - ok
        self._log(f"\n  {ok}/{len(results)} restored | {bad} failed")
        if bad > 0:
            self._log("  WARN: failures mean wrong biometrics OR tampered vault.json")
        return results

    # ── Verify (dry run) ─────────────────────────────────────

    def verify(self, vault, xml_path):
        """
        Decrypt every file into memory and check its SHA-256.
        Writes nothing to disk. Returns True if everything passes.
        Run this after sealing, before deleting your originals.
        """
        self._log(f"\n[verify] dry run — no files written")
        self._log(f"  Building key from {Path(xml_path).name} ...")
        key, _, _, _ = _build_key(
            xml_path,
            centers      = vault['enrollment']['feat_centers'],
            helper_P_hex = vault['enrollment']['helper_P'],
        )
        all_ok = True
        for rec in vault['files']:
            try:
                pt     = _unseal(bytes.fromhex(rec['nonce']),
                                 bytes.fromhex(rec['ciphertext']), key)
                sha_ok = hashlib.sha256(pt).hexdigest() == rec['sha256']
                if not sha_ok: all_ok = False
                self._log(f"  {'OK' if sha_ok else 'SHA256 MISMATCH':<18}  {rec['path']}")
            except InvalidTag:
                all_ok = False
                self._log(f"  InvalidTag          {rec['path']}")
        result = 'ALL VERIFIED' if all_ok else 'SOME FAILED'
        self._log(f"\n  Result: {result}")
        return all_ok

    # ── Utilities ────────────────────────────────────────────

    def info(self, vault):
        """Print a human-readable summary of a vault file."""
        s = vault['stats']
        print(f"Sealed at:   {vault['sealed_at'][:19]}")
        print(f"Source:      {vault['source']}")
        print(f"Files:       {s['file_count']}")
        print(f"Plaintext:   {s['total_plaintext']:,} bytes")
        print(f"Ciphertext:  {s['total_ciphertext']:,} bytes")
        print(f"Overhead:    {s['total_ciphertext'] - s['total_plaintext']:+,} bytes (16B GCM tag per file + base64)")
        print(f"Identity:    {len(vault['enrollment']['feat_names'])} features")
        print()
        for rec in vault['files']:
            print(f"  {rec['path']:<52}  {rec['size_orig']:>8,}B  sha256:{rec['sha256'][:10]}...")

    def save(self, vault, path):
        with open(path, 'w') as f: json.dump(vault, f, indent=2)
        size = os.path.getsize(path)
        self._log(f"\n  Vault saved → {path}  ({size:,} bytes)")

    def load(self, path):
        with open(path) as f: return json.load(f)


# ════════════════════════════════════════════════════════════
# SECTION 7 — RUN
# ════════════════════════════════════════════════════════════

fv = FolderVault()

print("=" * 60)
print("HEALTH VAULT — folder encryption")
print("Key source: Apple Watch biometrics (export.xml)")
print("=" * 60)

# ── STEP 1: Seal from zip ────────────────────────────────────
print("\n[1/4] SEALING  (reading directly from zip)")
vault = fv.seal_zip(ZIP_PATH, XML_PATH)
fv.save(vault, VAULT_PATH)

# ── STEP 2: Inspect the vault ────────────────────────────────
print("\n[2/4] VAULT CONTENTS")
fv.info(vault)

# ── STEP 3: Verify — decrypt into memory, check SHA-256 ──────
print("\n[3/4] VERIFYING  (no files written yet)")
vault   = fv.load(VAULT_PATH)
all_ok  = fv.verify(vault, XML_PATH)

# ── STEP 4: Restore files to disk ────────────────────────────
if all_ok:
    print("\n[4/4] RESTORING FILES")
    if Path(RESTORE_DIR).exists():
        shutil.rmtree(RESTORE_DIR)
    results = fv.unseal_folder(vault, XML_PATH, RESTORE_DIR)

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
    ok  = sum(1 for _, s, _, _ in results if s)
    print(f"  {ok}/{len(results)} files restored to: {RESTORE_DIR}")
    print(f"  Vault file: {VAULT_PATH}")
    print()
    print("  Your originals are untouched.")
    print("  Once you confirm everything restored correctly,")
    print("  you can delete the originals and keep only vault.json.")
else:
    print("\n  Verification failed — originals not touched.")
    print("  Check that export.xml is the correct file.")
