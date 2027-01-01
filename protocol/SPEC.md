# PNN/1 · Prefix Nearest Neighbor Protocol

**Draft 1 · 1 January 2027** · [Overview](README.md) · [Python reference](pnn.py) · [Conformance tests](test_pnn.py)

## 1. Result and assumptions

A client holds one vector of d probability scores. A server holds an ordered catalog of 1 to 2³² vectors of the same dimension. The result is the zero-based index of the row with minimum **exact squared Euclidean distance** to the client's original scores. The smallest index wins any tie. A floating-point reduction with intermediate rounding can differ from this definition.

A connection uses a reliable, ordered, bidirectional byte stream. The endpoints must agree in advance on the catalog version, feature order and model output schema. The server must keep the catalog stable for the lifetime of the connection. Use one request at a time. An application changing a catalog must use a new session and associate results with the correct version.

- Each component must be an IEEE 754 binary32 word between positive zero and one inclusive. Reject negative zero, out-of-range numbers, infinities and NaNs. The client may normalize zero signs before entering this interface if numeric zero is its intended semantics.
- Dimensions range from 1 to 4,096. The catalog need not be normalized. For the SUM and OMIT modes the **query** must satisfy the sum constraint below.
- A sender must validate its input before emitting any bytes. This protocol trusts that validation. A receiver cannot verify undisclosed bits. Use an appropriate protected transport and trusted producer. Version 1 supplies no authentication, catalog negotiation, multiplexing or recovery after framing errors.

The prime-indexed interpretation numbers bit planes from the most significant bit. Bit j of plane t has index td + j for feature j, both starting at zero. The wire format serializes fields in feature order. No prime values are transmitted.

## 2. Integer representation

Interpret each binary32 word as an unsigned integer u from 0 through 0x3f800000. Let e be the stored exponent and f the low 23 fraction bits. Decode its exact magnitude in units of 2⁻¹⁴⁹ as follows.

```text
U(u) = f                              if e = 0
U(u) = (2^23 + f) * 2^(e - 1)         otherwise
S    = 2^149
T    = 2^129
```

All powers here are mathematical exponentiation. Use arithmetic wide enough to avoid overflow. Accumulate the sum in these integer units. SUM and OMIT are legal only when the absolute difference between the sum and S is at most T, equivalent to a tolerance of 2⁻²⁰. Otherwise a client intending either mode must send FULL. The server must reject a visibly impossible sum in a constrained request or a fully disclosed constrained vector outside the band.

## 3. Framing

All numeric fields are unsigned and big-endian. Tags in the table are hexadecimal. The high nibble denotes version 1. Each request begins with a one-byte tag, a one-byte depth k and a two-byte dimension d, in that order. Every request carries exactly d component fields, including any zero-width field. Their lengths determine the request body size.

| Request | Tag | Legal k | Bits per component in first body | Sum band |
| --- | --- | --- | --- | --- |
| FULL | 10 | 32 | 32 each | No |
| BOX | 11 | 1 through 31 | k each | No |
| SUM | 12 | 1 through 31 | k each | Required |
| OMIT | 13 | 0 | 32 each except 0 for the last component, d ≥ 2 | Required |

For each field of width h, send its h **most significant** bits. Concatenate fields in feature order, high bit first. Pad only the **end of the body** with zero bits to a byte boundary. Body length is the ceiling of total field bits divided by eight. For a requested suffix, send the remaining 32 − h bits of every field in the same order, with separate end padding. Do not resend the prefix.

| Message | Direction | Encoding |
| --- | --- | --- |
| MATCH | Server to client | 18 followed by a four-byte index |
| MORE | Server to client | 19 alone |
| TAIL | Client to server | 1a followed by the suffix body |

This component-major packing supersedes the exploratory plane-major payload simulation. Wire lengths agree for uniform depths. The two byte layouts are incompatible.

## 4. State transitions

1. The client sends a request. The server checks the version, mode, k, dimension and body. It must reject nonzero padding, illegal fields and prefixes with no possible in-range completion.
2. For FULL the server returns MATCH. For a partial request the server may return MATCH only if it can prove the same index wins for every compatible completion. Otherwise it sends MORE. A conservative implementation may request MORE whenever uncertain.
3. After MORE the client sends one TAIL. The server reconstructs all original words from their high and low fields, validates them and returns MATCH using full exact distances. MORE cannot follow FULL or TAIL.
4. MATCH completes the transaction. Any unrecognized tag, invalid sequence, invalid field, truncation or timeout aborts the connection. Never guess an answer, reuse a desynchronized stream or treat a missing suffix as zeros. Set deadlines appropriate to the host transport.

A transaction uses at most two client messages and two server messages. A direct match costs nine framing and result bytes plus the first body. Refinement adds two tags and the separately padded suffix. A successful FULL query costs 9 + 4d bytes.

## 5. Reference certificate

A receiver can implement any sound certificate. The reference constructs lower and upper component bounds by completing each partial word with zeros and ones respectively, clipping the upper word to 0x3f800000. Convert both endpoints with U. Intersect this box with the permitted sum band when applicable.

Choose a feasible point in the continuous region, starting at the lower corner and adding mass in feature order until the lower sum bound is met if necessary. Nominate the nearest row a there. For each rival b, minimize the following difference over the entire region in integer units.

```math
D_b(x)-D_a(x)=\|b\|_2^2-\|a\|_2^2+2(a-b)\cdot x.
```

The quadratic query term cancels. For the box alone, each positive coefficient chooses its lower endpoint and each negative coefficient its upper endpoint. With a sum bound, begin at the lower corner. Process coordinates by increasing coefficient, filling negative coefficients up to capacity or the upper sum limit. Fill nonnegative coefficients only until the lower sum limit is satisfied. Moving mass from any more expensive available allocation to a cheaper one cannot increase the objective. All bounds and increments are integers, so this minimum can be computed exactly.

A positive minimum excludes the rival. A zero minimum also excludes it if a has the lower index. Send MATCH only when every rival is excluded. Otherwise request TAIL. The continuous region contains every permitted binary32 completion. This makes a successful certificate sound even when some real-valued points in the region are unreachable. It may request unnecessary refinements.

## 6. Conformance examples

Catalog rows in order are (1, 0), (0, 1) and (0.5, 0.5). The query is (0.5, 0.5). Its two words are both 0x3f000000. Spaces below separate bytes.

| Case | Sender | Bytes |
| --- | --- | --- |
| FULL | Client | `10 20 00 02 3f 00 00 00 3f 00 00 00` |
| | Server | `18 00 00 00 02` |
| SUM, 14 bits | Client | `12 0e 00 02 3f 00 fc 00` |
| | Server | `18 00 00 00 02` |
| SUM, 3 bits | Client | `12 03 00 02 24` |
| | Server | `19` |
| | Client | `1a f8 00 00 07 c0 00 00 00` |
| | Server | `18 00 00 00 02` |

The reference tests check both directions, including a stream that delivers one byte per read.
