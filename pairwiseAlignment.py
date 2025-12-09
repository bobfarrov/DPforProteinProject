from Bio import SeqIO
from Bio.Align import substitution_matrices

# 1. Load sequences
def load_fasta_seq(path):
    record = next(SeqIO.parse(path, "fasta"))
    return str(record.seq), record.id

s1, id1 = load_fasta_seq("cj1293.fasta")
s2, id2 = load_fasta_seq("hp0840.fasta")

# 2. Load BLOSUM50
blosum50 = substitution_matrices.load("BLOSUM50")

GAP_OPEN = 0       # as in the paper's R code
GAP_EXT = -8

def score(a, b):
    return blosum50[a][b]

def needleman_wunsch_affine(seq1, seq2):
    n, m = len(seq1), len(seq2)

    # DP matrices: M = match/mismatch, X = gap in seq1, Y = gap in seq2
    # Use very negative number for -infinity
    NEG_INF = -10**9

    M = [[NEG_INF]*(m+1) for _ in range(n+1)]
    X = [[NEG_INF]*(m+1) for _ in range(n+1)]
    Y = [[NEG_INF]*(m+1) for _ in range(n+1)]
    traceback = [[None]*(m+1) for _ in range(n+1)]

    # Initialization
    M[0][0] = 0
    X[0][0] = Y[0][0] = NEG_INF

    for i in range(1, n+1):
        M[i][0] = NEG_INF
        X[i][0] = GAP_OPEN + (i-1)*GAP_EXT
        Y[i][0] = NEG_INF
        traceback[i][0] = 'U'  # up (gap in seq2)

    for j in range(1, m+1):
        M[0][j] = NEG_INF
        X[0][j] = NEG_INF
        Y[0][j] = GAP_OPEN + (j-1)*GAP_EXT
        traceback[0][j] = 'L'  # left (gap in seq1)

    # Fill matrices
    for i in range(1, n+1):
        for j in range(1, m+1):
            # Update M
            best_M_prev = max(M[i-1][j-1], X[i-1][j-1], Y[i-1][j-1])
            M[i][j] = best_M_prev + score(seq1[i-1], seq2[j-1])

            # Update X: gap in seq2 (moving down)
            open_gap = M[i-1][j] + GAP_OPEN + GAP_EXT
            extend_gap = X[i-1][j] + GAP_EXT
            X[i][j] = max(open_gap, extend_gap)

            # Update Y: gap in seq1 (moving right)
            open_gap = M[i][j-1] + GAP_OPEN + GAP_EXT
            extend_gap = Y[i][j-1] + GAP_EXT
            Y[i][j] = max(open_gap, extend_gap)

            # For traceback, pick from which matrix and direction overall best comes
            best_val = max(M[i][j], X[i][j], Y[i][j])
            if best_val == M[i][j]:
                traceback[i][j] = 'D'  # diagonal
            elif best_val == X[i][j]:
                traceback[i][j] = 'U'  # up
            else:
                traceback[i][j] = 'L'  # left

    # Traceback
    i, j = n, m
    aln1, aln2 = [], []
    while i > 0 or j > 0:
        move = traceback[i][j]
        if move == 'D':
            aln1.append(seq1[i-1])
            aln2.append(seq2[j-1])
            i -= 1
            j -= 1
        elif move == 'U':
            aln1.append(seq1[i-1])
            aln2.append('-')
            i -= 1
        elif move == 'L':
            aln1.append('-')
            aln2.append(seq2[j-1])
            j -= 1
        else:
            break

    aln1 = ''.join(reversed(aln1))
    aln2 = ''.join(reversed(aln2))

    final_score = max(M[n][m], X[n][m], Y[n][m])
    return aln1, aln2, final_score

aln1, aln2, score_val = needleman_wunsch_affine(s1, s2)
print("Final score:", score_val)
print(aln1)
print(aln2)

# Percent identity
matches = sum(a == b for a, b in zip(aln1, aln2) if a != '-' and b != '-')
length = sum(1 for a, b in zip(aln1, aln2) if a != '-' and b != '-')
pid = 100 * matches / length
print(f"Percent identity: {pid:.2f}%")
