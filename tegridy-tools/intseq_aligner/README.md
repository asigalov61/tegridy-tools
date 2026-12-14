# Robust integer sequence aligner

***

## Quick start

```python
from intseq_aligner import IntegerSequenceAligner, plot_alignment
aln = IntegerSequenceAligner(verbose=1)
res = aln.align([1, 2, 3, 4, 5], [1, 2, 9, 3, 4, 5])
print(res.to_text())
plot_alignment(res, save="alignment.png")
```

***

### Project Los Angeles
### Tegridy Code 2026
