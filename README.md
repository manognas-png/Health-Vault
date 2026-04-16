# Health Vault

**Encrypt files using your Apple Watch biometrics as the only key.**

No password. No PIN. Your body is the key.

The system reads your Apple Health `export.xml`, extracts 19 stable biometric
features (resting heart rate, HRV, gait, VO2max, stair speed, basal energy),
derives an AES-256-GCM key from them, and uses it to encrypt any file or folder.
To decrypt, you provide a fresh `export.xml` — your biometrics re-derive the
same key automatically.

> **Note:** This project was developed with AI assistance (Claude by Anthropic).
> The cryptographic primitives are standard and verified against published test
> vectors. The test suite was written alongside the system and found two real
> bugs during development.

---

## How it works

```
export.xml  ──►  19 stable features  ──►  fuzzy commitment  ──►  K  (identity)
            └──►  8 entropy sources   ──►  SHAKE-256 pool   ──►  E  (entropy)
                                                                   │
                                                       HKDF(K⊕E) ──►  AES-256-GCM key
                                                                   │
your folder ──►  read each file  ──►  encrypt  ──►  vault.json
```

### Identity channel — 19 features from 9 sensor streams

| Feature | Your value | Why stable |
|---|---|---|
| Resting heart rate (mean + median) | 75 / 72 bpm | Changes only over weeks |
| HRV SDNN (mean + median) | 32 / 29.6 ms | Autonomic baseline |
| Step length (mean, p25, p75) | 28.7 in | Gait biomechanics |
| Double support % (mean, p25, p75) | 28.1% | Gait timing |
| Gait asymmetry (mean, p25, p75) | 3.2% | L/R balance |
| Stair ascent + descent speed | 1.02 / 1.14 ft/s | Musculoskeletal |
| Basal energy burned | 19.1 Cal | Metabolic rate |
| VO2 max | 31.7 mL/min/kg | Cardio fitness |
| Walking steadiness | 97.9% | Neurological balance |
| 6-minute walk distance | 499 m | Functional fitness |

### Entropy channel — 8 perturbation sources

| Source | Records | Why entropic |
|---|---|---|
| Beat-to-beat HR differences | 32,809 | Autonomic nervous system chaos |
| HRV SDNN session values | 487 | Session-to-session variance |
| RMSSD across HRV sessions | 487 | Instantaneous BPM jitter |
| Physical effort differences | 53,200 | Exertion noise |
| Active energy differences | 33,106 | Environment + behaviour noise |
| Environmental audio | 4,112 | Ambient sound randomness |
| Wrist temperature fractional digits | 7 | Circadian + environment noise |
| Walking speed stride variance | 11,168 | Micro-gait variation |

Each source is Von Neumann debiased to remove circadian autocorrelation,
then conditioned through domain-separated SHAKE-256. All 8 outputs are
XOR-chained into a 256-bit entropy pool.

### Drift tolerance

The identity vector uses 3 coarse bins over a ±40% window per feature.
This gives each bin a width of 26.7% of the enrolled value.

```
Safe drift:   ±13.3%   still decrypts correctly
Beyond ±13.3% moves to a different bin → different K → different key → InvalidTag
```

Normal physiological variation stays well within ±13.3%.
Re-enrollment is needed only after significant fitness changes
(e.g. recovering from injury, dramatic weight change).

---

## Security properties

| Property | Detail |
|---|---|
| Cipher | AES-256-GCM |
| Key derivation | HKDF-SHA256 (RFC 5869) |
| Identity binding | SHA3-256 fuzzy commitment |
| Entropy conditioning | Von Neumann debiasing + SHAKE-256 XOF |
| Stored secret | None — key lives only in your biometric history |
| Tamper detection | AES-GCM authentication tag on every file |
| Key size | 256 bits |
| Nonce | 96-bit random, unique per file |
| Per-file overhead | +16 bytes (GCM auth tag only) |

### What vault.json contains

```
enrollment/feat_centers    19 enrolled biometric values  (not secret)
enrollment/helper_P        fuzzy commitment helper        (not secret)
files/path                 original filename + folder structure
files/nonce                random 12-byte AES nonce
files/ciphertext           encrypted file bytes
files/sha256               SHA-256 of original for integrity check
stats/                     file count and sizes
```

**What it does NOT contain:** the AES key, any plaintext, raw sensor data.
`vault.json` is safe to store anywhere — it is useless without `export.xml`.

---

## Quickstart — Google Colab

```python
# Cell 1 — install
!pip install cryptography numpy lxml -q
```

```python
# Cell 2 — set paths (edit these)
XML_PATH    = '/content/export.xml'      # Apple Health export
ZIP_PATH    = '/content/my_folder.zip'   # your folder, zipped
VAULT_PATH  = '/content/vault.json'      # where vault is saved
RESTORE_DIR = '/content/restored'        # where files come back
```

```python
# Cell 3 — run (upload health_vault.py to Colab first)
exec(open('health_vault.py').read())
```

```python
# Cell 4 — decrypt later
from pathlib import Path
import shutil

fv    = FolderVault()
vault = fv.load(VAULT_PATH)
fv.info(vault)

if Path(RESTORE_DIR).exists():
    shutil.rmtree(RESTORE_DIR)

results = fv.unseal_folder(vault, XML_PATH, RESTORE_DIR)
ok = sum(1 for _, s, _, _ in results if s)
print(f'{ok}/{len(results)} files restored to {RESTORE_DIR}')
```

---

## Quickstart — local Python

```bash
# Install
pip install cryptography numpy lxml

# Seal a folder
python health_vault.py /path/to/export.xml /path/to/folder.zip

# Or edit the paths at the top of health_vault.py and run directly
python health_vault.py
```

---

## API

```python
fv = FolderVault()

# Seal from a zip (no need to unzip first)
vault = fv.seal_zip('my_folder.zip', 'export.xml')
fv.save(vault, 'vault.json')

# Seal from a folder on disk
vault = fv.seal_folder('my_folder/', 'export.xml')
fv.save(vault, 'vault.json')

# Inspect without decrypting
vault = fv.load('vault.json')
fv.info(vault)

# Verify (dry run, nothing written to disk)
ok = fv.verify(vault, 'export.xml')

# Decrypt and restore
fv.unseal_folder(vault, 'export.xml', 'restored/')
```

---

## How to export Apple Health data

1. Open the **Health** app on iPhone
2. Tap your profile picture (top right)
3. Scroll down → **Export All Health Data**
4. Tap **Export** → share or save the zip
5. Unzip — `export.xml` is inside

The more data you have the better. Tested on 608 days / 209,272 records.

---

## Tests

The test suite was developed alongside the system and covers 32 cases
across 5 categories. Tests were written with AI assistance and run
against real Apple Watch data.

```bash
python test_health_vault.py /path/to/export.xml
# Expected: 32/32 passed
```

### What is tested

**Correctness (6 tests)**
- Basic encrypt/decrypt roundtrip
- Repeated decryption produces identical result (5x)
- Multiple payload types: 1B, 1KB, zeros, 0xFF, random 256B
- 10 enrollments produce 10 unique ciphertexts (random nonce)
- AES key is absent from vault.json
- Bundle has correct structure and field lengths

**Security / tamper (7 tests)**
- 1-bit ciphertext flip raises InvalidTag
- Last-byte flip raises InvalidTag
- Random nonce raises exception
- Random helper_P produces wrong or failed decrypt
- 3x feature center corruption produces wrong key
- Entropy pool is deterministic for same input
- 1-bit K change flips >100/256 key bits (avalanche property)

**Drift / tolerance (7 tests)**
- +8% drift on stable features still decrypts
- -8% drift on stable features still decrypts
- +12% drift (inside ±13.3% safe zone) still decrypts
- +55% drift (outside ±40% window) correctly fails
- walk_speed drift changes entropy pool (expected — shared stream)
- Quantization reproducible with same centers
- At 10% drift all bins remain stable

**Entropy quality (6 tests)**
- Pool is exactly 32 bytes (256 bits)
- Pool is not all-zeros or all-0xFF
- Von Neumann debiasing reduces byte count
- Von Neumann handles uniform/alternating input
- HKDF output matches RFC 5869 Test Case 1 exactly
- AES-GCM auth tag rejects 1-bit ciphertext flip

**Edge cases (6 tests)**
- Sparse export (2 streams only) roundtrips
- No HRV sessions present — graceful degradation
- 1 MB payload roundtrips correctly
- All-byte-values payload (0x00–0xFF) roundtrips
- Empty payload roundtrips
- Bundle survives JSON serialise → deserialise cycle

### Bugs found by tests during development

**Bug 1 — Quantization bin overflow:**
The original design used 256 bins over a ±15% window, placing enrolled
values at bin 127. An 8% drift moved features to bin 195 — a different bin —
causing SHA3-256 commitment to produce a completely different K.
Fix: switched to 3 bins over ±40% window, giving each bin 26.7% width.

**Bug 2 — Shared stream conflict:**
`walk_speed` and `hrv` both fed the stable identity vector AND the entropy pool.
Drifting them changed both K and E simultaneously, making drift recovery
impossible. Fix: removed `walk_speed` from the identity vector, keeping
it only as an entropy source.

---

## Requirements

```
python       >= 3.10
cryptography >= 38.0
numpy        >= 1.21
lxml         >= 4.9
```

```bash
pip install cryptography numpy lxml
```

---

## Limitations

- Requires Apple Watch data — tested on Series 9, 608 days of history
- Re-enrollment needed if physiology drifts beyond ±13.3% on stable features
- `vault.json` stores ciphertext as hex inside JSON — roughly 2x original size on disk
- Not a replacement for full-disk encryption — protects specific files
- No multi-user support — one export.xml per vault

---

## Repository structure

```
health_vault.py          complete system — engine + FolderVault class + CLI
test_health_vault.py     32-test suite (AI-assisted, runs on real data)
requirements.txt         python dependencies
.gitignore               blocks export.xml, vault.json, health data
README.md                this file
```

---

## Disclaimer

This project is for educational and personal use. It has not been
professionally audited. The cryptographic primitives (AES-256-GCM,
HKDF-SHA256, SHA3-256) are standard and well-vetted. The biometric
key derivation layer is novel and has not undergone formal security review.
Do not rely on this as your only layer of protection for highly sensitive data.

---

## License

MIT
