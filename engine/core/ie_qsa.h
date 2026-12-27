#ifndef IE_QSA_H
#define IE_QSA_H

/* Raw index keys are only read to pool complete groups of four. A ring holds
 * one 4096-token prompt chunk, the previous tail and speculative rows. The
 * pooled index and Q4/Q8 K/V arrays still cover every position in the context. */
#define IE_QSA_RAW_ROWS 8192u
static inline unsigned ie_qsa_raw_row(unsigned pos) { return pos & (IE_QSA_RAW_ROWS - 1u); }

#endif
