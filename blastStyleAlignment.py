#!/usr/bin/env python3
"""
BLAST-style local alignment (second part of the project)

- k-mer seeding
- ungapped HSP extension with BLOSUM62
- HSP filtering
- Smith–Waterman local DP around each HSP
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional


# --------------------- BLOSUM62 MATRIX --------------------- #
# Amino acid order used in the matrix
AA_ORDER = "ARNDCQEGHILKMFPSTWYV"

# Standard BLOSUM62 (subset, 20x20, symmetric)
# Source: NCBI / BLAST default
BLOSUM62 = [
    # A   R   N   D   C   Q   E   G   H   I   L   K   M   F   P   S   T   W   Y   V
    [ 4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0],  # A
    [-1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3],  # R
    [-2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3],  # N
    [-2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3],  # D
    [ 0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],  # C
    [-1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2],  # Q
    [-1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2],  # E
    [ 0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3],  # G
    [-2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3],  # H
    [-1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3],  # I
    [-1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1],  # L
    [-1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2],  # K
    [-1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1],  # M
    [-2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1],  # F
    [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2],  # P
    [ 1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2],  # S
    [ 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0],  # T
    [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3],  # W
    [-2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1],  # Y
    [ 0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4],  # V
]

# Map AA pair to score
BLOSUM62_DICT: Dict[Tuple[str, str], int] = {}
for i, a1 in enumerate(AA_ORDER):
    for j, a2 in enumerate(AA_ORDER):
        BLOSUM62_DICT[(a1, a2)] = BLOSUM62[i][j]


def blosum62(a: str, b: str) -> int:
    """Return substitution score for amino acids a and b."""
    return BLOSUM62_DICT.get((a, b), -4)  # default mismatch if unknown


# --------------------- FASTA READER --------------------- #

def read_fasta(path: str) -> str:
    """Read a FASTA file and return the concatenated sequence."""
    seq = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(">"):
                continue
            seq.append(line)
    return "".join(seq).upper()


# --------------------- K-MER SEEDING --------------------- #

def build_kmer_index(seq: str, k: int) -> Dict[str, List[int]]:
    """Index all k-mers of seq -> positions."""
    index: Dict[str, List[int]] = {}
    for i in range(len(seq) - k + 1):
        kmer = seq[i:i+k]
        index.setdefault(kmer, []).append(i)
    return index


@dataclass
class HSP:
    q_start: int
    q_end: int
    s_start: int
    s_end: int
    score: int


def extend_seed(
    query: str,
    subject: str,
    q_pos: int,
    s_pos: int,
    k: int,
    drop_off: int,
) -> HSP:
    """
    Ungapped extension of a k-mer seed starting at (q_pos, s_pos).

    Returns the best-scoring contiguous segment (HSP).
    """
    # Initial score for the k-mer itself
    score = 0
    for t in range(k):
        score += blosum62(query[q_pos + t], subject[s_pos + t])

    best_score = score
    best_q_start = q_pos
    best_q_end = q_pos + k
    best_s_start = s_pos
    best_s_end = s_pos + k

    # Extend to the right
    cur_score = score
    i = q_pos + k
    j = s_pos + k
    while i < len(query) and j < len(subject):
        cur_score += blosum62(query[i], subject[j])
        if cur_score > best_score:
            best_score = cur_score
            best_q_end = i + 1
            best_s_end = j + 1
        # BLAST-style drop-off
        if best_score - cur_score > drop_off:
            break
        i += 1
        j += 1

    # Extend to the left
    cur_score = score
    i = q_pos - 1
    j = s_pos - 1
    while i >= 0 and j >= 0:
        cur_score += blosum62(query[i], subject[j])
        if cur_score > best_score:
            best_score = cur_score
            best_q_start = i
            best_s_start = j
        if best_score - cur_score > drop_off:
            break
        i -= 1
        j -= 1

    return HSP(best_q_start, best_q_end, best_s_start, best_s_end, best_score)


# --------------------- HSP FINDING + FILTERING --------------------- #

# Max number of non-redundant HSPs to keep (you can change this)
MAX_HSPS = 10

def _interval_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    """Return length of overlap between [a_start, a_end) and [b_start, b_end)."""
    left = max(a_start, b_start)
    right = min(a_end, b_end)
    return max(0, right - left)


def _filter_redundant_hsps(hsps: List[HSP],
                           min_overlap_fraction: float = 0.5,
                           max_hsps: int = MAX_HSPS) -> List[HSP]:
    """
    BLAST-style HSP filtering:
    - Sort by score
    - Keep an HSP only if it is not strongly overlapping with a better one
      on BOTH query and subject.
    - Optionally cap the number of HSPs.
    """
    if not hsps:
        return []

    # Sort by score descending (should already be, but just to be safe)
    hsps_sorted = sorted(hsps, key=lambda h: h.score, reverse=True)

    kept: List[HSP] = []
    for h in hsps_sorted:
        redundant = False
        h_q_len = h.q_end - h.q_start
        h_s_len = h.s_end - h.s_start

        for g in kept:
            g_q_len = g.q_end - g.q_start
            g_s_len = g.s_end - g.s_start

            q_ov = _interval_overlap(h.q_start, h.q_end, g.q_start, g.q_end)
            s_ov = _interval_overlap(h.s_start, h.s_end, g.s_start, g.s_end)

            # If most of the smaller HSP is covered in BOTH dimensions, treat as redundant
            if (q_ov >= min_overlap_fraction * min(h_q_len, g_q_len) and
                s_ov >= min_overlap_fraction * min(h_s_len, g_s_len)):
                redundant = True
                break

        if not redundant:
            kept.append(h)
            if max_hsps is not None and len(kept) >= max_hsps:
                break

    return kept


def find_hsps(
    query: str,
    subject: str,
    k: int = 3,
    drop_off: int = 10,
    min_hsp_score: int = 30,
) -> List[HSP]:
    """Find HSPs using k-mer seeding and ungapped extension, then filter them."""
    index = build_kmer_index(subject, k)
    hsps: List[HSP] = []

    seen_seeds = set()
    for q_pos in range(len(query) - k + 1):
        kmer = query[q_pos:q_pos + k]
        if kmer not in index:
            continue
        for s_pos in index[kmer]:
            # Avoid repeating same seed
            if (q_pos, s_pos) in seen_seeds:
                continue
            seen_seeds.add((q_pos, s_pos))
            hsp = extend_seed(query, subject, q_pos, s_pos, k, drop_off)
            if hsp.score >= min_hsp_score:
                hsps.append(hsp)

    # Sort HSPs by score descending
    hsps.sort(key=lambda h: h.score, reverse=True)

    # BLAST-style HSP filtering to reduce redundant HSPs
    filtered = _filter_redundant_hsps(hsps)

    return filtered


# --------------------- SMITH–WATERMAN LOCAL DP --------------------- #

@dataclass
class AlignmentResult:
    score: int
    q_start: int
    q_end: int
    s_start: int
    s_end: int
    q_aln: str
    s_aln: str
    identity: float
    positives: float


def smith_waterman(
    query: str,
    subject: str,
    gap_penalty: int = -4,
) -> AlignmentResult:
    """
    Local alignment (Smith–Waterman) with linear gap penalty.
    Returns best local alignment.
    """
    m, n = len(query), len(subject)

    # DP matrices
    H = [[0] * (n + 1) for _ in range(m + 1)]  # scores
    traceback = [[0] * (n + 1) for _ in range(m + 1)]  # 0=stop,1=diag,2=up,3=left

    best_score = 0
    best_pos = (0, 0)

    for i in range(1, m + 1):
        qi = query[i - 1]
        for j in range(1, n + 1):
            sj = subject[j - 1]
            diag = H[i - 1][j - 1] + blosum62(qi, sj)
            up = H[i - 1][j] + gap_penalty
            left = H[i][j - 1] + gap_penalty
            best = max(0, diag, up, left)

            H[i][j] = best
            if best == 0:
                traceback[i][j] = 0
            elif best == diag:
                traceback[i][j] = 1
            elif best == up:
                traceback[i][j] = 2
            else:
                traceback[i][j] = 3

            if best > best_score:
                best_score = best
                best_pos = (i, j)

    # Traceback
    i, j = best_pos
    q_aln = []
    s_aln = []
    while traceback[i][j] != 0:
        if traceback[i][j] == 1:  # diag
            q_aln.append(query[i - 1])
            s_aln.append(subject[j - 1])
            i -= 1
            j -= 1
        elif traceback[i][j] == 2:  # up
            q_aln.append(query[i - 1])
            s_aln.append('-')
            i -= 1
        else:  # left
            q_aln.append('-')
            s_aln.append(subject[j - 1])
            j -= 1

    q_aln.reverse()
    s_aln.reverse()
    q_aln_str = "".join(q_aln)
    s_aln_str = "".join(s_aln)

    # Calculate identity and positives
    ident = pos = 0
    for a, b in zip(q_aln_str, s_aln_str):
        if a == b and a != '-':
            ident += 1
        if a != '-' and b != '-' and blosum62(a, b) > 0:
            pos += 1

    length = len(q_aln_str)
    identity = ident / length if length > 0 else 0.0
    positives = pos / length if length > 0 else 0.0

    q_start = i
    s_start = j
    q_end = best_pos[0]
    s_end = best_pos[1]

    return AlignmentResult(
        score=best_score,
        q_start=q_start,
        q_end=q_end,
        s_start=s_start,
        s_end=s_end,
        q_aln=q_aln_str,
        s_aln=s_aln_str,
        identity=identity,
        positives=positives,
    )


# --------------------- BLAST-STYLE DRIVER --------------------- #

def run_blast_style(
    query: str,
    subject: str,
    k: int = 3,
    drop_off: int = 10,
    min_hsp_score: int = 30,
    flank: int = 20,
) -> List[AlignmentResult]:
    """
    Full BLAST-style pipeline:
    - HSP discovery
    - HSP filtering (remove redundant HSPs, cap number)
    - Local SW only around each HSP (with flanking window)
    """
    hsps = find_hsps(query, subject, k=k, drop_off=drop_off, min_hsp_score=min_hsp_score)

    if not hsps:
        print("No HSPs found.")
        return []

    print(f"Found {len(hsps)} non-redundant HSP(s) after filtering. Showing up to top 5:")
    for i, h in enumerate(hsps[:5], start=1):
        print(
            f"  HSP {i}: q[{h.q_start}:{h.q_end}] vs s[{h.s_start}:{h.s_end}], "
            f"score={h.score}"
        )

    results: List[AlignmentResult] = []

    for idx, h in enumerate(hsps, start=1):
        q_start = max(0, h.q_start - flank)
        q_end = min(len(query), h.q_end + flank)
        s_start = max(0, h.s_start - flank)
        s_end = min(len(subject), h.s_end + flank)

        q_sub = query[q_start:q_end]
        s_sub = subject[s_start:s_end]

        aln = smith_waterman(q_sub, s_sub)
        # Map local indices back to global coordinates
        aln.q_start += q_start
        aln.q_end += q_start
        aln.s_start += s_start
        aln.s_end += s_start

        print(f"\n=== Local alignment around HSP {idx} ===")
        print_alignment(aln, query_name="Query", subject_name="Subject")

        results.append(aln)

    return results


def print_alignment(aln: AlignmentResult,
                    query_name: str = "Query",
                    subject_name: str = "Subject",
                    line_width: int = 60) -> None:
    """Pretty-print alignment similar to BLAST style."""
    print(
        f"Score: {aln.score}  "
        f"Identities: {int(aln.identity * 100)}%  "
        f"Positives: {int(aln.positives * 100)}%"
    )
    print(
        f"{query_name} range: {aln.q_start + 1}..{aln.q_end}, "
        f"{subject_name} range: {aln.s_start + 1}..{aln.s_end}"
    )

    q = aln.q_aln
    s = aln.s_aln
    mid = []

    for a, b in zip(q, s):
        if a == b and a != '-':
            mid.append('|')
        elif a != '-' and b != '-' and blosum62(a, b) > 0:
            mid.append('+')
        else:
            mid.append(' ')
    mid = "".join(mid)

    for i in range(0, len(q), line_width):
        q_seg = q[i:i+line_width]
        m_seg = mid[i:i+line_width]
        s_seg = s[i:i+line_width]
        print(f"{query_name:>7}  {q_seg}")
        print(f"{'':>7}  {m_seg}")
        print(f"{subject_name:>7}  {s_seg}")
        print()


# --------------------- MAIN (EXAMPLE) --------------------- #

if __name__ == "__main__":
    # Example: put your sequences here OR load from FASTA files.

    # Option 1: hard-coded sequences (short example)
    # query_seq = "MFNGKNILITGGTGSFGKTYTKVLLENYKPNKIIIYSRDELKQFEMA"
    # subject_seq = "MLDNQTILITGGTGSFGKCFVRKVLDTTNAKKIIVYSRDELKQSEMA"

    # Option 2: read full sequences from FASTA files
    # Replace these with your actual file paths
    # query_seq = read_fasta("CJ1293.fasta")
    # subject_seq = read_fasta("UDP_GlcNAc_dehydratase.fasta")

    # For now I put placeholders – you will replace them:
    query_seq = "MFNGKNILITGGTGSFGKTYTKVLLENYKPNKIIIYSRDELKQFEMASIFNAPYMRYFIGDVRDKERLSAAMRDVDFVIHAAAMKHVPIAEYNPMECIKTNIRGAQNVIDACFENGVKKCIALSTDKACNPVNLYGATKLASDKLFVAANNIAGNKQTRFGVTRYGNVVGSRGSVVPFFKKLINEGAKELPITDTRMTRFWISLEDGVKFVLSNFERMHGGEIFIPKIPSMKITDLAHALAPHLSHKIIGIRAGEKLHEIMISSDDSHLTYEFENYYAISPSIKFVDKDNDFSINALGEKGQKVKDGFSYSSDNNPLWASEKELLEIINHTEVF"
    subject_seq = "MPNHQNMLDNQTILITGGTGSFGKCFVRKVLDTTNAKKIIVYSRDELKQSEMAMEFNDPRMRFFIGDVRDLERLNYALEGVDICIHAAALKHVPIAEYNPLECIKTNIMGASNVINACLKNAISQVIALSTDKAANPINLYGATKLCSDKLFVSANNFKGSSQTQFSVVRYGNVVGSRGSVVPFFKKLVQNKASEIPITDIRMTRFWITLDEGVSFVLKSLKRMHGGEIFVPKIPSMKMTDLAKALAPNTPTKIIGIRPGEKLHEVMIPKDESHLALEFEDFFIIQPTISFQTPKDYTLTKLHEKGQKVAPDFEYSSHNNNQWLEPDDLLKLL"

    print(f"Query length:   {len(query_seq)}")
    print(f"Subject length: {len(subject_seq)}")

    # Parameters roughly similar to BLAST style
    run_blast_style(
        query_seq,
        subject_seq,
        k=3,
        drop_off=10,
        min_hsp_score=40,
        flank=25,
    )
