# GEKKO 1.3.3 — Observed Integration Contracts

**Status:** Phase 0 audit, first pass
**Audited artifact:** `gekko-1.3.3-py3-none-any.whl` from PyPI
**SHA-256:** `70552837864e2bf864322fe4ac5522f1e8ae20965c772dffc0ee545c386e183e`
**Audit date:** 2026-11-22
**Audit environment:** Python 3.13.18, NumPy 2.5.5, Linux x86-64
**Evidence:** source reading of the files listed below, plus the runtime probe in
[`tools/audit/gekko_1_3_3_probe.py`](../../tools/audit/gekko_1_3_3_probe.py) with captured output in
[`audit/gekko-1.3.3-probe-output.txt`](audit/gekko-1.3.3-probe-output.txt).

> These are **observed** behaviors of one pinned release. None of them is a documented, stable
> GEKKO API. Every item below that the Rust backend relies on must have a pinned regression test
> (see §12) so an upstream change is detected instead of silently misinterpreted.

---

## 0. Files audited

| File | Lines | Role |
|---|---:|---|
| `gekko/__init__.py` | 9 | Exports `GEKKO`; also imports `gk_mcp` eagerly |
| `gekko/gekko.py` | 2560 | `GEKKO` class: entity constructors, objects, `solve()` |
| `gekko/gk_operators.py` | 219 | `GK_Operators` (string-building operator overloads), `GK_Value`, `GK_Intermediate` |
| `gekko/gk_variable.py` | 220 | `GKVariable`, `GK_SV`, `GK_CV`, `.dt()` |
| `gekko/gk_parameter.py` | 208 | `GKParameter`, `GK_FV`, `GK_MV` |
| `gekko/properties.py` | 85 | Per-type option lists (input / output / inout) |
| `gekko/gk_global_options.py` | 178 | `GKGlobalOptions`: defaults and option write-protection |
| `gekko/gk_solver_extension.py` | 309 | `SOLVER_EXTENSION` dispatch, `GKConverter` base class |
| `gekko/gk_solver_extension_pyomo.py` | 415 | Pyomo converter (string re-parser) |
| `gekko/gk_solver_extension_amplpy.py` | 416 | AMPL converter |
| `gekko/gk_write_files.py` | 423 | `.apm`, `.csv`, `.info`, `measurements.dbs` writers |
| `gekko/gk_post_solve.py` | 109 | `results.json` / `options.json` load-back |
| `gekko/apm.py` | 182 | Remote server HTTP client (`urllib`) |
| `gekko/gk_mcp.py` | 1427 | MCP tooling (skimmed: imported at package import; not on the solve path) |

The wheel bundles the APMonitor executables `gekko/bin/apm`, `apm.exe`, `apm_mac`, `apm_arm`,
`apm_aarch64`. The Python package is MIT-licensed (© Advanced Process Solutions, LLC); the
bundled binaries are not source and are out of bounds for this project (spec §19).

---

## 1. The model lives in plain Python lists on the `GEKKO` instance

`GEKKO.__init__` creates these containers. They are the entire model; there is no other
representation until `solve()` writes files.

| Attribute | Element type | Filled by |
|---|---|---|
| `_constants` | `GK_Operators` | `Const()` |
| `_parameters` | `GKParameter`, `GK_FV`, `GK_MV` | `Param()`, `FV()`, `MV()`, and some objects |
| `_variables` | `GKVariable`, `GK_SV`, `GK_CV` | `Var()`, `SV()`, `CV()`, and many objects |
| `_intermediates` | `GK_Intermediate` | `Intermediate()` |
| `_inter_equations` | `str` (parallel to `_intermediates`) | `Intermediate()` |
| `_equations` | `EquationObj` (`.value: str`) | `Equation()`, `Equations()`, objects |
| `_objectives` | `str` prefixed `"minimize "` / `"maximize "` | `Obj()`, `Minimize()`, `Maximize()` |
| `_connections` | `str` | `Connection()`, `fix*()`, `free*()`, objects |
| `_objects` | `str` like `"sum_1 = sum(3)"` | object builders (`sum`, `pwl`, `abs2`, …) |
| `_compounds` | `str` | `chemical` module |
| `_raw` | `str` (raw APM text) | `Raw()` |
| `time` | `None` or array-like | user assignment `m.time = …` |
| `options` | `GKGlobalOptions` | always |
| `solver_options` | `list[str]` or `dict` | user |
| `_path` | temp directory | `tempfile.mkdtemp()` in `__init__` |
| `_extra_files` | `list[str]` file names in `_path` | object builders that write data files |

**Contract for the adapter:** extraction reads these lists in order. List order is the
declaration order and is the only ordering GEKKO guarantees.

---

## 2. Expressions are strings, not trees

`GK_Operators` overloads Python operators so that every operation returns a **new
`GK_Operators` whose `NAME` is the concatenated expression text**. No expression tree survives;
only the final string does.

| Python | Emitted text |
|---|---|
| `a + b` | `(a+b)` |
| `a - b` | `(a-b)` |
| `a * b` | `((a)*(b))` |
| `a / b` | `((a)/(b))` |
| `a ** b` | `((a)^(b))` |
| `-a` | `(-a)` |
| `b + a` (reflected, `b` numeric) | `(b+a)` |
| `b - a` (reflected) | `(b-a)` |
| `b * a` (reflected) | `((b)*(a))` |
| `b / a` (reflected) | `(b/a)` — **note: no inner parentheses** |
| `b ** a` (reflected) | `(b^a)` — **note: no inner parentheses** |
| `abs(a)` | `abs(a)` |
| `a == b` | `a=b` |
| `a < b`, `a <= b`, `a > b`, `a >= b` | `a<b`, `a<=b`, `a>b`, `a>=b` |

Observed examples (probe):

```text
m.Equation(x**2 + y == 7)        -> '(((v1)^(2))+v2)=7'
m.Equation(x - -2 >= y*1e-6)     -> '(x--2)>=((v2)*(1e-06))'
m.Equation(-x == m.tanh(y)*np.float64(2.5)) -> '(-x)=((tanh(v2))*(2.5))'
m.Minimize((x-3)**2 + (y-2)**2)  -> 'minimize ((((x-3))^(2))+(((v2-2))^(2)))'
```

### 2.1 Functions emitted by `GEKKO` methods

| Method | Emitted text |
|---|---|
| `m.abs` | `abs(z)` |
| `m.acos`, `m.asin`, `m.atan` | `acos(z)`, `asin(z)`, `atan(z)` |
| `m.acosh` | `log(z+sqrt((z)^2-1))` (expanded in Python) |
| `m.asinh` | `log(z+sqrt((z)^2+1))` (expanded in Python) |
| `m.atanh` | `0.5*log((1+z)/(1-z))` (expanded in Python) |
| `m.cos`, `m.sin`, `m.tan` | `cos(z)`, `sin(z)`, `tan(z)` |
| `m.cosh`, `m.sinh`, `m.tanh` | `cosh(z)`, `sinh(z)`, `tanh(z)` |
| `m.erf`, `m.erfc` | `erf(z)`, `erfc(z)` |
| `m.exp`, `m.log`, `m.log10`, `m.sqrt` | `exp(z)`, `log(z)`, `log10(z)`, `sqrt(z)` |
| `m.sigmoid` | `sigmd(z)` |

The expanded `acosh/asinh/atanh` forms are **not** wrapped in an outer parenthesis pair and
the `atanh` form contains a bare `0.5*` prefix, so operator precedence must be honored by the
parser; the text is not always fully parenthesized.

### 2.2 Lexical contract the Rust parser must accept

Derived from the above and from the Pyomo/AMPL converters' handling:

- **Identifiers:** entity names (`[a-z0-9_]+` after GEKKO sanitizing, see §3), possibly with an
  `int_` prefix, plus `$name` for time derivatives (§5).
- **Numbers:** Python `str()` of `int`, `float`, `numpy` scalars: `2`, `2.5`, `1e-06`, `1e+20`,
  `-3.0` (inside text, see sign rules), and potentially `nan`, `inf`, `True`/`False`. NumPy 2's
  `str(np.float64(2.5))` is `2.5` (its `repr` would differ; GEKKO uses `str`).
- **Sign runs:** unary signs appear directly after binary operators, e.g. `(x--2)`, `(x+-2)`,
  `((a)*(-b))`. GEKKO's own `.apm` writer and the Pyomo/AMPL converters fix these with the
  textual rewrite `++→+`, `--→+`, `+-→-`, `-+→-`. **The Rust parser must instead implement
  unary `+`/`-` correctly** and must not depend on textual sign rewriting.
- **Binary operators:** `+ - * / ^`. `^` is exponentiation (right-associative per standard math;
  GEKKO always parenthesizes forward powers but not reflected ones — needs a test).
- **Relational operators (top level of an equation only):** `=`, `<`, `<=`, `>`, `>=`. Note `=`
  (single) is equality. Strict and non-strict inequalities are textually distinct; APMonitor and
  the AMPL converter treat strict as non-strict. **Assumption A-1:** the Rust backend treats
  `<`/`>` as `<=`/`>=` and documents it.
- **Function calls:** the closed set in §2.1 plus any APM functions a user writes via raw text.
  Anything outside the supported set is a structured `UnsupportedFeature`/`ParseError`.
- **Objective prefix:** `minimize ` or `maximize ` followed by one expression.

### 2.3 Consequences

1. There is no Python-side AST to walk; **the adapter must parse strings** (ADR-0003).
2. String size grows with expression depth. GEKKO itself caps `m.sum()` of NumPy arrays at
   1000 elements / 15000 characters before switching to a `sum` object (§8.2).
3. NumPy arrays of GEKKO variables multiply element-wise into object arrays
   (`np.array([1.,2.])*x` → `ndarray`), so `Equations()` over arrays yields one string per
   element; the adapter sees only strings.
4. Chained comparisons such as `1 < x < 3` raise `TypeError` inside GEKKO (`__len__` on an
   unset value), so they never reach the backend.

---

## 3. Naming

| Entity | Default name | User name (`name=`) |
|---|---|---|
| `Const` | `i<N>` from a **process-global** counter `GK_Operators.count` | `re.sub(r'\W+','_',name).lower()` |
| `Param`, `FV`, `MV` | `p<len(_parameters)+1>` (shared counter across Param/FV/MV) | sanitized, lowercase |
| `Var`, `SV`, `CV` | `v<len(_variables)+1>` (shared across Var/SV/CV) | sanitized, lowercase |
| `Intermediate` | `i<N>` from the **process-global** counter | sanitized, lowercase |
| integer `FV/MV/SV/CV` | `int_` prepended (twice-guarded: in `GEKKO.*` and in the class) | |
| objects | `<type><k>` / `<type>_<k>` with `k = len(_objects)+1`, e.g. `sum_1`, `abs2_2`, `pwl3`, `periodic_obj_4` | n/a |

Observed: an `Intermediate` created in a second model in the same process was named `i1`,
because the counter is shared across all `GEKKO` instances.

**Contracts and consequences**

- Names are unique within a model only by construction; user-provided names can collide with
  defaults (e.g. a user `Var(name='v2')`). GEKKO does not check (see `gk_debug.name_check`, only
  at `debug>=3`). **The adapter must detect duplicate names and raise before solving.**
- Names are not stable across processes (intermediates/constants) and must not be used as the
  Rust entity identity. The Rust IR assigns its own dense integer IDs at extraction time, and
  keeps the GEKKO name as a display/lookup key (spec §4.3).
- Integer-ness is visible both as `.integer` and as the `int_` name prefix. The existing
  converters use the prefix. The adapter should read `.integer` and cross-check the prefix.
- Attribute access is case-insensitive via `__getattr__` (`x.name`, `x.NAME`, `x.value`,
  `x.VALUE` all work). Internally the names are stored upper-case in `__dict__`.

---

## 4. Entities, values and per-entity options

### 4.1 Class hierarchy and `type`

```text
GK_Operators
├── GKParameter          type=None   (Param)
│   └── GK_FV            type='FV'
│       └── GK_MV        type='MV'
├── GKVariable           type=None   (Var)
│   └── GK_SV            type='SV'
│       └── GK_CV        type='CV'
└── GK_Intermediate
```

`Const` is a bare `GK_Operators` with a scalar value (arrays rejected).

### 4.2 Values: `GK_Value`

- `entity.VALUE` is a `GK_Value` (list subclass wrapper). `entity.value` resolves to the same
  object through the case-insensitive getter. The payload is `GK_Value.value`: a scalar, list,
  or `ndarray` (pandas `Series` is unwrapped to `.values` on assignment).
- `GK_Value.change` tracks user edits: `False` (unchanged since last write), `True` (whole value
  replaced), or a `list` of changed indices (element assignment).
- `_write_csv()` (normal path) **mutates** values: it broadcasts scalars to `len(m.time)` arrays
  and resets `change` to `False`. After a solve, `load_results()` replaces `VALUE` with result
  lists and resets `change`.
- A value can itself be a `GK_Operators` (symbolic initialization); the CSV writer skips it.

**Contract:** The Rust adapter must read values without mutating them before solve, must
replicate the broadcast rules (scalar → horizon; length must equal `len(time)` for IMODE>3;
IMODE 1/3 only scalars; IMODE 2 permits data-length arrays), and must reproduce the change-flag
semantics after solving (§9). The change flag decides, on repeated solves, whether a user
value overrides the backend's carried-over state — this is central to MPC/MHE cycling (§10).

### 4.3 Option lists (from `properties.py`)

Write-protection: setting an **output** option raises `AttributeError` unless the value is a
tuple `(True, value)`; setting an unknown option raises. Inputs and inouts are free to set.

| Type | Inputs | Inout | Outputs |
|---|---|---|---|
| `Param` | LOWER, UPPER | VALUE | — |
| `FV` | + CRITICAL, DMAX, DMAXHI, DMAXLO, FSTATUS, MEAS, PSTATUS, STATUS, VDVL, VLACTION, VLHI, VLLO | VALUE | LSTVAL, NEWVAL |
| `MV` | FV inputs + COST, DCOST, MV_STEP_HOR, REQONCTRL, TIER | VALUE | FV outputs + AWS, DPRED, NXTVAL, PRED |
| `Var` | LOWER, UPPER | VALUE | — |
| `SV` | + FSTATUS, MEAS | VALUE | MODEL, PRED |
| `CV` | SV inputs + COST, CRITICAL, FDELAY, MEAS_GAP, PSTATUS, SP, SPHI, SPLO, STATUS, TAU, TIER, TR_INIT, TR_OPEN, VDVL, VLACTION, VLHI, VLLO, WMEAS, WMODEL, WSP, WSPHI, WSPLO | VALUE, BIAS | SV outputs + LSTVAL |

Constructor defaults are `None` for nearly everything, i.e. "use APMonitor default". Exceptions
observed: `CV.FDELAY = 0`, `CV.TR_INIT = 0`. **The actual numerical defaults applied when an
option is `None` live inside APMonitor and are not visible in this source.** They must be taken
from public APMonitor/GEKKO documentation and recorded per option in the compatibility manifest
with a test (Assumption A-2).

Bounds: `lb`/`ub` set `LOWER`/`UPPER`. `pwl(..., bound_x=True)` and `cspline(..., bound_x=True)`
set bounds on the user's variable as a side effect.

### 4.4 `MEAS` and `.meas()`

`FV.meas()` / `CV.meas()` set `MEAS` and **write files** (`measurements.dbs`, a tag file) into
`_path`. Setting `MEAS` directly does not write files. The normal CSV writer turns a non-`None`
`MEAS` into a `measurement` marker (last horizon point minus `FDELAY` for CVs in IMODE 5/8,
otherwise index 1) and then resets `MEAS` to `None`.
**Contract:** the adapter reads `MEAS` attributes, never the files, and must reset `MEAS` after a
successful extraction to match GEKKO's consume-once semantics.

---

## 5. Differential notation

- `x.dt()` returns `GK_Derivative('$' + x.name)`; calling it returns itself.
- In equation text a derivative is the token `$name`, e.g. `'$v1=((((-p1))*(v1))+p2)'`.
- Only first derivatives of a named Var/SV/CV/MV are expressible this way. A derivative of an
  expression must be introduced through an auxiliary variable by the user.
- In IMODE 1–3 every derivative is zero (A-48): APMonitor solves the steady state of the
  differential equations.
- `m.integral(x)` is sugar: creates `y = Var(0)` and `Equation(y.dt() == x)`.

**Contract:** a variable is a differential state iff `$name` appears in some equation. Derivative
tokens are only meaningful when `m.time` is set and IMODE ≥ 4; otherwise reject.

---

## 6. Equations, intermediates and objectives

- `Equation(expr)` stores `EquationObj(str(expr))`; lists/tuples recurse. `Equations(list)` is the
  same. Equation text has exactly one top-level relational operator.
- `Intermediate(expr)` stores the expression string in `_inter_equations[k]` and the
  `GK_Intermediate` in `_intermediates[k]`. Intermediates are **explicit definitions**
  (`name = expr`), evaluated in declaration order, and may reference earlier intermediates.
  The Pyomo/AMPL converters model them as extra variables plus equality constraints; APMonitor
  treats them as explicit substitutions. **Decision for Rust:** treat them as shared
  sub-expression definitions (inlined into the DAG), not as extra decision variables
  (ADR-0003). Their values are written back after a solve.
- Objectives: `Obj`/`Minimize` → `"minimize " + expr`, `Maximize` → `"maximize " + expr`.
  Multiple objectives are **summed** (`OBJFCNVAL` is documented as the sum, see
  `GKConverter.get_objective_values`); `maximize f` contributes `-f` to a minimization.
  In dynamic modes the objective expression is evaluated at each horizon point and summed —
  **Assumption A-3**, to be confirmed against the reference backend with a test.
- `m.Raw(text)` appends raw APM text. **Rust backend: always `UnsupportedFeature`.**

---

## 7. Connections

`Connection(var1, var2=None, pos1=None, pos2=None, node1='end', node2='end')` appends strings:

| Call | Strings appended |
|---|---|
| `Connection(a, b)` | `a=b` (alias / merge: `b` becomes an alias of `a`) |
| `Connection(a)` | `a=fixed` |
| `Connection(a, 3.0)` | `a=3.0`, `a=fixed`, and records `(0, 3.0)` in `a._override_csv` |
| `fix(a, val, pos)` | `Connection(a, val, pos1=pos)` |
| `fix_initial(a, v)` | `p(1).n(1).a=v` (+ `=fixed` if numeric) |
| `fix_final(a, v)` | `p(end).n(end).a=v`, `p(end).n(end).a=fixed` |
| `free(a, pos)` | `a=calculated` or `p(pos).n(end).a=calculated` |
| `free_initial(a)` / `fixed_initial=False` | `p(1).n(1).a=calculated` |
| object wiring | `a = obj.attr` or `a = obj.attr[i]` (**spaces around `=`**) |

Spacing is inconsistent (`=` vs ` = `). Position syntax is `p(<int|end>).n(<int|end>).<name>`.

**Contracts**

- Default dynamic semantics: differential states have a **fixed initial condition** at
  `p(1).n(1)` unless freed. This default lives in APMonitor, not in Python (Assumption A-4).
- Value connections pin values in the CSV via `_override_csv` so the CSV does not override them.
- `Connection` validates little (TODOs in source). The adapter must validate: referenced names
  exist, positions are within the horizon, FV-to-point rules.
- Object wiring connections are not general equalities; they bind object ports (§8).

---

## 8. Built-in objects

### 8.1 Representation

Each object is the string `"<objname> = <objtype>"` (optionally with an argument, e.g.
`sum_1 = sum(3)`) in `_objects`, plus port bindings in `_connections`, plus — for data-driven
objects — **data files written to `_path` at definition time** and listed in `_extra_files`.

| Builder | Object string | Data files in `_path` | Notes |
|---|---|---|---|
| `abs2(x)` | `abs2_k = abs` | — | MPCC-based smooth abs |
| `abs3(x)` | (none: equations + `int` var) | — | binary var; **sets `options.SOLVER = 1`** |
| `arx(p, y, u)` | `sysak = arx` | `sysak.txt`, `.alpha.txt`, `.beta.txt`, `.gamma.txt` | time series; ports `u`, `y` (or `u[i]`, `y[i]`) |
| `axb(A, b, …)` | `axbk = axb` | `axbk.txt`, `.a.txt`, `.b.txt` | ports `x[i]`; prints debug output to stdout |
| `bspline(...)` | `bsplinek = bspline` | `bsplinek_info.csv`, `_x.csv`, `_y.csv`, `_z.csv` | 2-D spline; ports `x`, `y`, `z` |
| `cspline(x, y, xd, yd)` | `csplinek = cspline` | `csplinek.csv` | 1-D spline; ports `x_data`, `y_data` |
| `delay(u, y, steps)` | via `arx` | arx files | |
| `if2` | equations using `sign2` object | — | MPCC |
| `if3` | equations + `int` var | — | binary; sets `SOLVER = 1` |
| `integral(x)` | equation only | — | `y.dt() == x` |
| `max2/min2/sign2` | `max2_k = max`, `min2_k = min`, `sign2_k = sign` | — | MPCC; ports `x[1]`, `x[2]`, `y` (sign: `x`, `y`) |
| `max3/min3/sign3` | equations + `int` var | — | binary |
| `periodic(v)` | `periodic_obj_k = periodic` | — | `v[end] = v[0]` |
| `pwl(x, y, xd, yd)` | `pwlk = pwl` | `pwlk.txt` | piecewise linear |
| `qobj(b, A, …)` | `qobjk = qobj` | `qobjk.txt`, `.a.txt`, `.b.txt` | quadratic objective; ports `x[i]` |
| `sos1(values)` | equations + `int` vars | — | discrete |
| `state_space(A,B,C,…)` | `statespacek = lti` | `statespacek.txt`, `.a.txt`, `.b.txt`, `.c.txt` (+ `.d`, `.e`) | creates SV (`x[i]`), MV (`u[i]`), CV (`y[i]`) |
| `sum(list)` | `sum_k = sum(n)` | — | NumPy ≤1000 elements is inlined as `+` text instead |
| `vsum(x)` | `vsum_obj_k = vsum` | — | sum over horizon |
| `sysid(...)` | builds and **solves** a GEKKO model internally | — | out of scope |

Object strings and file names above were confirmed by the probe (`k` = `len(_objects)+1`). File
*formats* have not yet been specified; that is part of OQ-1.

### 8.2 Contracts and decisions

- An object's semantics are defined by APMonitor, not by the Python source. The Python side only
  records the type and ports. **Each supported object needs its own written mathematical spec**
  taken from public GEKKO/APMonitor documentation, plus tests.
- Data for `pwl`, `cspline`, `arx`, `axb`, `qobj`, `state_space`, `bspline` exists **only** in files
  in `_path`. The Rust adapter therefore either (a) reads those data files (not APMonitor model
  files, but GEKKO-written data) or (b) wraps the builders to capture arrays in memory. Open
  question OQ-1, tracked in ADR-0009. Until resolved, these objects are `unsupported`.
- Objects that introduce integer variables or switch `SOLVER` to APOPT (`abs3`, `if3`, `max3`,
  `min3`, `sign3`, `sos1`) are plain equations on binary variables; since ADR-0017 they are
  solved by branch and bound, never relaxed.
- MPCC objects (`abs2`, `max2`, `min2`, `sign2`, `if2`) are continuous but need complementarity
  handling in the NLP; they are deferred until Phase 4 robustness work.
- `sum` and `vsum` are first-release candidates (pure linear, no data files).

---

## 9. Results and status write-back (normal path)

`solve()` normal path: `_build_model` → `_write_csv` → `_generate_dbs_file` →
`_write_solver_options` → `_write_info` → run `apm` (local `subprocess.Popen`) or HTTP to server
→ `_sanitize_results_json` → `load_results()` → `load_JSON()`.

- `load_results()` reads `results.json` (`{name: [values...]}`) and assigns `vp.VALUE = list`,
  then `vp.value.change = False`, for every parameter, intermediate (`i.value.value = …`) and
  variable. Missing names print a message, they do not raise.
- `load_JSON()` reads `options.json`: copies every global **output and inout** option from
  `data['APM']` into `m.options.__dict__` (bypassing write-protection), and per FV/MV/SV/CV the
  type's output/inout options (`PRED` may be an array of up to 11 values `PRED[0..10]`;
  `DPRED[1..10]`).
- Global outputs: `APPINFO`, `APPINFOCHG`, `APPSTATUS`, `CTRLMODE`, `ITERATIONS`, `OBJFCNVAL`,
  `SOLVESTATUS`, `SOLVETIME`. Global inouts: `BAD_CYCLES`, `COLDSTART`, `CTRL_HOR`, `CTRL_TIME`,
  `CYCLECOUNT`, `PRED_HOR`, `PRED_TIME`.
- Defaults before any solve: `APPSTATUS=1`, `SOLVESTATUS=1`, `OBJFCNVAL=0.0`, `ITERATIONS=1`,
  `SOLVETIME=1.0`, `CYCLECOUNT=0`. **These defaults read as success.** A Rust failure must
  explicitly set failing values (and raise), never leave the defaults in place (spec Rule 1, §4.4).
- Failure on the normal path: if APM output contains `@error` and `debug>=1`, `solve()` raises
  `Exception(apm_error)`. The meaning of `SOLVESTATUS=0/1` and `APPSTATUS` values is APMonitor's;
  the documented convention is `1 = success`, `0 = failure` (Assumption A-5, to verify).
- `CYCLECOUNT` increments per solve in APMonitor and gates whether `.info` is rewritten.

**Contract for the Rust result adapter** (mirrors `load_results` + `load_JSON` + `GKConverter.store`):

1. Write `VALUE` as a Python list (length 1 for steady state, `len(time)` for dynamic), set
   `change = False`.
2. Write intermediates' `value.value` and reset `change`.
3. Write global outputs through `m.options.__dict__` or `(True, value)` tuples.
4. Write per-entity outputs (`PRED`, `NEWVAL`, `LSTVAL`, `NXTVAL`, `MODEL`, …) only where the
   Rust backend actually computes them; otherwise leave `None` and mark "not computed" in the
   manifest. Never fabricate.
5. Increment `CYCLECOUNT` on success.
6. Attach a Rust-specific diagnostics object (e.g. `m._rust_result`) — new attribute, no clash.

---

## 10. Repeated solves and state

The normal path relies on APMonitor's on-disk state in `_path` (`.t0` warm-start files,
`.dxdt`, previous results) together with `TIME_SHIFT` and the `change` flags, so that only
user-changed values are re-sent. `clear_data()` deletes the CSV and `.t0`/`.dxdt` files.

**Contract:** the Rust backend must hold equivalent per-model session state in memory (compiled
model, last solution, multipliers, shifted horizon), keyed to the `GEKKO` instance (it is not
hashable, see §12 — key by `id()` with a weak reference or by attaching an attribute). Values
whose `change` flag is `False` come from the session state; changed values override it. Exact
`TIME_SHIFT` semantics must be specified from documentation and verified against the reference.

---

## 11. Solver-extension dispatch (the integration point)

### 11.1 Option validation

`SOLVER_EXTENSION` is a plain input option (default `0`). `GKGlobalOptions.__setattr__` checks
**only the option name, never its value.** Assigning `"RUST"` is accepted silently.

### 11.2 Dispatch in `GEKKO.solve()`

```python
# gekko.py, solve(), after integer warning and solver_options dict→list conversion
solver_extension_option = self.options.SOLVER_EXTENSION
if solver_extension_option and not (isinstance(solver_extension_option, str)
                                    and solver_extension_option.upper() == "GEKKO"):
    self.solver_extension(disp=disp)
    return
```

Then in `gk_solver_extension.solver_extension()`:

```python
if isinstance(solver, int):
    raise ValueError("Solver extension requires a string for m.options.SOLVER ...")
...
if solver_library in [1, "AMPL", "AMPLPY"]:   self.solver_extension_amplpy(disp)
elif solver_library in [2, "PYOMO"]:          self.solver_extension_pyomo(disp)
else: raise ValueError("Solver extension library not recognized. ...")
```

### 11.3 Observed behavior with `SOLVER_EXTENSION = "RUST"` (probe, unpatched 1.3.3)

| Setup | Result |
|---|---|
| `SOLVER` left at default `3` | `ValueError: Solver extension requires a string for m.options.SOLVER` |
| `SOLVER = "rust"` | `ValueError: Solver extension library not recognized.` |
| `SOLVER_EXTENSION = 0`, `SOLVER = 3` | normal path: writes `.apm`, `.csv`, `.info`, `measurements.dbs`, then `subprocess.Popen([.../bin/apm, model])` — caught by the probe's guard |

So **unpatched GEKKO never silently falls back to APMonitor** when an unknown extension is set,
which is good. But registering the string alone is insufficient, exactly as the spec warned.

### 11.4 Required patch (minimal)

1. In `solver_extension()`, dispatch `"RUST"` **before** the "SOLVER must be a string" check,
   because the Rust backend does not use `SOLVER` to pick an external solver. A numeric
   `SOLVER` must be either ignored-with-documentation or validated by the Rust backend.
2. Add `solver_extension_rust(self, disp)` that imports `gekko_rust` lazily and raises
   `ImportError` with an install hint if absent (mirrors the Pyomo/AMPL pattern). No fallback.
3. Fix the existing error message (it says `0 or 'AMPL'`, but `0` means GEKKO).
4. Leave `solve()`'s guard unchanged; it already routes any truthy non-`"GEKKO"` value.
5. Do not use `solve_with_converter`: it calls `c.store()` which writes `VALUE = [scalar]` and
   would be wrong for dynamic models; the Rust adapter owns result write-back.

The patch can also be applied without forking via monkey-patching `GEKKO.solver_extension` from
`gekko_rust` (useful for tests), but the supported route is a small upstreamable patch
(ADR-0005).

### 11.5 Side effects that happen before dispatch (must be accounted for)

- `GEKKO.__init__` **always** creates a temp directory (`tempfile.mkdtemp`). Harmless, no APM.
- `GEKKO(remote=True)` sends `clear all` to the APMonitor server **in the constructor**, before
  any solve. The Rust path must require `remote=False`, or reject `remote=True` models with a
  clear error. It cannot un-send the constructor request — users must construct with
  `remote=False`. (The built-in converters only print a warning and flip `_remote`.)
- Integer variables trigger a printed warning about relaxation **before** dispatch. The Rust
  backend then solves them as integers by branch and bound (ADR-0017, A-39), never relaxed.
- `solver_options` dict is converted to a list of `"key value"` strings before dispatch.
- Object builders (`pwl`, `cspline`, `arx`, …) and `.meas()` write files into `_path` at model
  definition time, independent of the solver.
- Importing `gekko` imports `gk_mcp` (stdlib `subprocess` is imported, not called).

### 11.6 Proof obligations for "no APMonitor" (spec §4.2, Phase 1 item 10)

A test fixture must, for every Rust-path test:

1. Replace `subprocess.Popen`, `subprocess.run`, `os.system`, `os.startfile` with functions
   that raise, and patch `gekko.apm.cmd`, `gekko.apm.get_file` and `urllib.request.urlopen`
   to raise.
2. Snapshot `m._path` before and after: assert no `*.apm`, `*.csv`, `*.info`,
   `measurements.dbs`, `*.opt`, `results.json`, `options.json` was created by the Rust path.
   Files listed in `m._extra_files` are exempt: GEKKO's object methods (`cspline`, `bspline`,
   `state_space`) write them when the user calls them, before any solve (ADR-0009).
3. Assert `_build_model`, `_write_csv`, `_generate_dbs_file`, `_write_solver_options`,
   `_write_info`, `load_results`, `load_JSON` were never called (spy wrappers).
4. Run with a socket guard (`socket.socket.connect` raising).

---

## 12. Pinned contract tests to write in Phase 0/1

Each row becomes a test in `tests/compatibility/test_gekko_1_3_3_contracts.py`, failing loudly
if a future GEKKO release changes the behavior.

| ID | Contract |
|---|---|
| C-01 | Operator text table of §2 (each operator, forward and reflected) |
| C-02 | Function text table of §2.1, including expanded `acosh/asinh/atanh` |
| C-03 | Default naming of §3, including the process-global intermediate counter |
| C-04 | `name=` sanitizing and lower-casing |
| C-05 | `$name` derivative token |
| C-06 | Objective prefixes `minimize `/`maximize ` |
| C-07 | Connection string forms of §7, including spacing variants |
| C-08 | Object string forms for `sum`, `vsum`, `periodic`, `abs2`, `pwl`, `cspline` |
| C-09 | Option lists of §4.3 equal `properties.py` |
| C-10 | Global option defaults (§9) |
| C-11 | `SOLVER_EXTENSION` dispatch behavior of §11.3 on unpatched GEKKO |
| C-12 | `GK_Value.change` transitions on scalar set, array set, element set |
| C-13 | GEKKO entities are unhashable (adapter must not use them as dict keys) |
| C-14 | Output-option write protection and the `(True, value)` override |

---

## 13. Assumptions and open questions

| ID | Item | How it will be resolved |
|---|---|---|
| A-1 | Strict `<`/`>` are treated as `<=`/`>=` | Document; differential test vs reference |
| A-2 | APMonitor numeric defaults for `None` options | Public docs → manifest; tests per option |
| A-3 | Dynamic objectives are summed over every collocation node after t_0, interior nodes included (revised in Phase 6; the Phase 5 rule "grid points t_1 … t_N" only differs for NODES > 2) | Validated (Phase 6): `exam_2016_2.py` (IMODE 6, NODES = 3) reaches APMonitor's objective 35.6871 only this way (18.16 with grid points only) |
| A-4 | Differential states have fixed initial conditions by default | Validated (Phase 5): in IMODE 4 every variable keeps its given value at t_0 (A-15); 15 upstream IMODE 4 models match frozen APMonitor references (reference-agreement.md) |
| A-5 | `APPSTATUS`/`SOLVESTATUS` = 1 success, 0 failure | Docs + reference runs on infeasible models |
| A-6 | `^` with reflected powers (`2^x^y`) parses with standard right associativity | Parser test against reference evaluation |
| A-7 | `NODES` counts collocation points per element including the start point | Validated (Phase 5): Gauss–Lobatto points, NC = X D⁻¹ matches GEKKO's `hw_collocation.py` table (`collocation_matrix_matches_gekko_table`), NODES = 2 is implicit Euler (`test_hw_collocation_implicit_euler`), global order NODES − 1 measured; IMODE 4 references with NODES 2, 3, 4 match (docs/numerical/collocation.md) |
| A-8 | `sigmd(x)` (from `m.sigmoid`) is the logistic function 1/(1+e^-x) | Evaluation test `test_13_sigmoid_equations_array`; differential test vs reference when fixtures exist |
| A-9 | Derivative of `abs` at 0 is the subgradient 0 (and `abs''` = 0); GEKKO/APMonitor behavior at the kink is undocumented | `derivative_domain_errors_are_reported_not_clamped`; differential test vs reference when fixtures exist |
| A-10 | IMODE 1 (steady-state simulation) is solved as the NLP "find x with c(x) in its bounds", i.e. by the same interior-point method as IMODE 3 with no objective; for a square system without bounds this is a damped Newton method | `test_imode1_square_system_is_newton`, `square_system_with_singular_jacobian_at_start`; differential test vs reference (P2-R) |
| A-11 | `FV.STATUS=1` makes the FV a single decision value in IMODE 3 and has no effect in IMODE 1 (simulation has no degrees of freedom) | `test_fv_status_1_is_a_decision_in_imode3`, `test_fv_status_0_and_imode1_status_stay_fixed`; differential test vs reference (P2-R) |
| A-12 | `RTOL`/`OTOL` map to one tolerance `tol = min(RTOL, OTOL)` on the scaled KKT error of docs/numerical/interior-point.md §6; `MAX_ITER`, `MAX_TIME` are the iteration and wall-clock limits; `SOLVER` is ignored on the Rust path. APMonitor's exact use of RTOL/OTOL is undocumented | `test_options_map_to_solver_settings`; compare iteration counts and accuracy vs reference (P2-R) |
| A-13 | Rust agrees with an APMonitor reference when the objective is within 1e-5·(1+\|f_ref\|) and every decision variable within 1e-4·(1+\|x_ref\|); references converge at RTOL = OTOL = 1e-6, and APOPT and IPOPT differ from each other by up to ~1e-5 on HS021. Where the optimum is not unique, both points must also pass the independent KKT check. Owner's rule (2026-11-24): a better Rust answer (KKT-verified and at least as good; for IMODE 4, smaller equation violation) is acceptable, only a worse one is a failure; both counts are reported | `tests/python/test_reference_agreement.py`; `tools/reference/compare_rust.py` |
| A-14 | Steady state: `Connection(a, b)` between two `m.Var` merges them; `b` is an alias of `a`, has no variable of its own, and takes `a`'s value; `a` keeps its own bounds and initial value and `b`'s are ignored (GEKKO docstring: "the first variable retains all of the properties"). Chains resolve to the first variable. A `sum(n)` object adds the equation `y = x[1] + … + x[n]` for its connected ports (inputs may be variables or parameters); each port must be bound exactly once. Connections that involve parameters/FV/MV/SV/CV, values (`fixed`, a number), `calculated` or positions stay unsupported | `lower.rs` tests `sum_object_and_alias`, `alias_chains_resolve_to_first`, `bad_connections_are_reported`; `test_m_sum_object_through_m_solve`, `test_connection_merges_two_vars`, `test_unsupported_connections_raise_before_solving`; corpus models vs frozen references |
| A-15 | IMODE 4: equations are imposed at every collocation node after t_0 but not at t_0, where every variable (differential or algebraic) keeps its given value; a parameter (Param, MV, FV) is held over each interval: interior nodes of interval k use its value at t_{k-1} and the end node its value at t_k | `index1_algebraic_and_parameter_input`, `test_decay_with_mv_input_and_intermediate`; `exam_2015_2.py` (a time-varying input) matches the APMonitor reference to 1.5e-9 |
| A-16 | IMODE 4 is simulation: an MV is an input trajectory, SV and CV are state variables, FV STATUS has no effect, and tuning or set-point options (STATUS, FSTATUS, SP, COST, ...) have no effect. `MEAS` is rejected before solving because its effect is not consistent across references (hw_MHEandMPC: the MV takes MEAS over the horizon; mhe_example: it does not) | `test_decay_with_mv_input_and_intermediate`, `test_measurement_rejected_before_solving`, `measurements_are_rejected`; reference agreement (IMODE 4 section) |
| A-17 | `c.value = x` after `c = m.Const(...)` stores a lowercase `value` attribute that GEKKO writes to the model instead of `VALUE`; it can be an expression of other constants. The adapter reads `c.__dict__["value"]` when present, and Rust folds a symbolic value to a number (non-constant → InvalidModel) | `symbolic_constants_fold`; `hw_reservoirs.py` uses it (references re-frozen with the fixed adapter; constants 0.03, i0/2, 2·i0, 0) |
| A-18 | IMODE 6 (docs/numerical/mpc-option-semantics.md part 3): an MV with STATUS = 1 has one value per time step, u at t_0 fixed at its value, a move allowed at t_1 and then every MV_STEP_HOR steps; with MV_TYPE = 0 it is held like a parameter (A-15: interior nodes of step k use u_{k−1}, the node t_k uses u_k; revised in Phase 6), with MV_TYPE = 1 it moves linearly from u_{k−1} to u_k (at the rounded points of A-49); the move at step k costs DCOST·(1 + MV_DCOST_SLOPE·(k − 1))·\|Δu_k\|^p with p = CV_TYPE; DMAX/DMAXHI/DMAXLO limit Δu_k to the value times h_k / h_1 (revised 2026-12-15, review N-03: APMonitor scales the limit by the step length on a non-uniform grid); COST adds COST·u_k for k ≥ 1. An FV with STATUS = 1 is one value over the horizon. A CV with STATUS = 1 adds, at every collocation node of steps k ≥ max(1, CV_WGT_START − 1) (APMonitor counts time points from 1; revised 2026-12-15, review N-04) (interior nodes included, like A-3; revised in Phase 6), WSP·(y_k − r_k)² (CV_TYPE = 2) or WSPHI·max(0, y_k − r⁺_k) + WSPLO·max(0, r⁻_k − y_k) (CV_TYPE = 1), where r solves τ r' + r = SP (SPHI, SPLO) from the set point (TR_INIT = 0) or from y(t_0) with a band TR_OPEN·(SPHI − SPLO) wide (TR_INIT ≥ 1), discretized by the model's collocation; COST adds COST·y_k. Defaults from tuning_params.rst, except the set points (A-45) and TAU = 1 (the documented 60 does not reproduce hw_NMPC.py). ℓ₁ move slacks are bounded by min(UPPER − LOWER, DMAX) when finite, which never cuts the optimum | `hw_cruisecontrol.py` reproduces APMonitor's objective 2862.0130 and MV trajectory to 1.3e-8 only with the DCOST slope, squared moves and the collocated trajectory; `benchmark2` (MV_TYPE = 1, NODES = 4) and the other IMODE 6 references (reference-agreement.md, IMODE 6 section); closed-form tests in `tests/python/test_dynamic.py` and `crates/gekko-rs-solvers/tests/optimal_control.rs`; revisions: `fishing_optimization_test.py` and `gekko_examples.ipynb` #091da6 (NODES = 3) match the MV trajectory to 2e-5 only with the hold (0.18 otherwise), `mpc_closedloop.py` (NODES = 3) gives 108.885 vs APMonitor 108.885 with interior CV terms (54.20 without), `hw_NMPC.py` gives 68.3064 vs 68.3064 with TAU = 1 (8.19 with 60), `Energy_Dispatch.ipynb` #42627d needs the slack bound (unbounded slacks drifted to 3.5e4 and cost 4.0 in the objective) |
| A-19 | A value outside [LOWER, UPPER] (scalar or trajectory, any entity) is moved to the nearer limit before solving (tuning_params.rst, UPPER: "If the variable guess value is above the upper limit, it is adjusted to the upper limit") | `hw_MHEandMPC.py`: an FV with value 10 and limits [1, 3] acts as 3 in the APMonitor reference (its reported values are 3.0); objective then agrees (0.49514 vs 0.49513) |
| A-20 | `fix`, `free`, `fix_initial`, `fix_final`, `free_initial`, `free_final` and `Connection` with positions (gekko.py 1.3.3 writes `[p(i).n(j).]x = value | fixed | calculated` and `a = p(i).n(j).b`). `p(i).n(j)` is node j of step i: node 1 is t_{i−1}, node NODES (`end`) is t_i, interior nodes are the collocation nodes, and `p(0).n(end)` is t_0. `x = value` fixes the copies at that point to the value and also overrides the value array where GEKKO's `_override_csv` does (index 0 without a position, the last index for `end`, else i); `x = fixed` fixes the copies at their current values; `x = calculated` gives them the entity's bounds (frees t_0 too). `m.free(p)` on a Param makes it a variable at every node; on an FV/MV it is rejected (`conn.free`). `a = p(i).n(j).b` with an FV `a` is the equality a = b(t). Steady state: fixing or freeing without a position applies to the one value; a position is rejected (`conn.position`). APMonitor reports a freed parameter's t_0 value as its input value even when fixed there (test_fix_free.py, 1.0 vs 0.9); that value enters no equation | `test_free_initial_and_fix_final`, `test_fix_at_position_zero_sets_the_initial_value`, `test_fv_tied_to_final_value`, `test_freed_parameter_becomes_a_decision`, `test_steady_state_fix_and_free`, `position_connections_parse`, `horizon_points_follow_gekko_positions`; references: test_fix_free.py (5.3160), benchmark_jennings (50.0002 vs 50.0023), fishing_optimization (−21381.6), gekko_examples #091da6 and gekko_18examples #8bb09f (−106906.08) |
| A-21 | `m.periodic(x)`: x(t_N) = x(t_0), with t_0 still fixed (gekko.py docstring; periodic_test.py and the Energy_Dispatch references end where they start). `m.sign2(x)` (APMonitor `sign` object): x = s_b − s_a, s_a, s_b ≥ 0, −1 ≤ y ≤ 1, and the objective term s_a (1 + y) + s_b (1 − y) at every node (APMonitor's MPEC example `sign.apm`). APMonitor's own objective for `sign` is not this one: test_if2.py has the same trajectory (1e-6) but APMonitor reports −0.0022, not ≈ 0 | `test_periodic_fv_rate_is_zero`, `test_periodic_mv_returns_to_its_start`, `test_sign2_switches_at_zero`; references above |
| A-22 | Before the first solve (CYCLECOUNT = 0), a CV's MEAS has no effect in IMODE 6: BIAS stays at its given value (0) and the CV starts from its value (all four references with MEAS: hw_LMPC, hw_NMPC, mpc_closedloop, mpc_nonlinear report BIAS 0 and MODEL = value). Later solves: A-26 | `test_cv_measurement_before_first_solve_has_no_effect`; hw_LMPC.py matches APMonitor (7.88e-4) |
| A-23 | IMODE 2: one copy of the steady-state model per data row (the length of the array values); an FV with STATUS=1 is one value for all rows, an MV with STATUS=1 one free value per row with no move cost; a CV is fitted with FSTATUS=1 (default 1, A-24); fix/free/position connections are rejected (docs/numerical/estimation.md) | `test_imode2_regression_matches_least_squares`, `test_imode2_mv_per_row`, `test_imode2_without_decisions_is_a_simulation_per_row` |
| A-24 | Measurement terms (IMODE 2 and 5, CV FSTATUS default 1: exam_2015_2.py's IMODE 5 reference fits a CV that leaves it unset): EV_TYPE=2 → WMEAS (y − ŷ)² + WMODEL (y − y_p)²; EV_TYPE=1 → WMEAS (e⁺ + e⁻) outside a band of half-width MEAS_GAP/2 (default 1e-3 per CV_options.rst; tuning_params.rst says 1.0) plus WMODEL |y − y_p|. The prior y_p is the CV's value array (on later cycles its shifted values, A-26). IMODE 5 penalizes t_1 … t_N (t_0 is fixed); IMODE 5 measures MV moves with EV_TYPE and adds a STATUS=0 MV's DCOST move cost as a constant (exam_2015_2: 402.37 of 39721.74). hw_HIV_test.py's reference objective is (WMEAS + WMODEL) SSE exactly | `test_imode5_decay_rate_l2`, `test_imode5_l1_dead_band`; exam_2015_2 IMODE 5 (39721.738391 vs 39721.738381), hw_MHEandMPC IMODE 5 (MEAS_GAP 0.25, calls 1–4 match) |
| A-25 | COLDSTART ≥ 1 turns FV/MV decisions, CV set points and IMODE 2/5 measurement terms off for that solve (hw_HIV.py and hw_HIV_test.py: APMonitor objective 0 on the COLDSTART = 2 solve although the CV's FSTATUS is at its default 1, which fits a CV elsewhere, A-24) and is reset to 0 after success (global.rst); COLDSTART = 2 also starts from an interval-by-interval solve (`gekko_rs_solvers::sequential`), which changes only the starting point | `test_coldstart_turns_decisions_off`, `test_coldstart_2_sequential_start_simulation`, `test_coldstart_drops_measurement_terms`, `sequential_start_is_the_implicit_euler_solution` |
| A-26 | Cycling (solves after the first, CYCLECOUNT ≥ 1, dynamic modes): values the user did not set since the last solve are the previous solution moved TIME_SHIFT steps toward t_0 (last value repeated; FV/MV clipped to their bounds); changed indices keep the user's values. MEAS applies only to an entity whose change flag is False (with values set, GEKKO's `_write_csv` writes the text "measurement" into that csv cell and clears MEAS before measurements.dbs). FV/MV MEAS: whole horizon in IMODE 4 and for STATUS=0 in IMODE 6; t_N for a STATUS=0 MV in IMODE 5; t_0 for an IMODE 6 MV decision, whose t_0 otherwise keeps its last measured value when FSTATUS = 1 (default; shifted with FSTATUS = 0; hw_NMPC). CV MEAS: IMODE 6 BIAS = MEAS − y(t_0), objective on y + BIAS, reported values unbiased, BIAS kept otherwise; a STATUS=0 CV in IMODE 6 starts from its MEAS instead (hw_NMPC); IMODE 5 window = previous window shifted with MEAS at t_{N−FDELAY} (the adapter keeps it between solves; node-level rules in A-27), the cell GEKKO left as "measurement" has no measurement and no prior; IMODE 4 ignores it. Steady-state MEAS, SV MEAS, fractional FSTATUS on FV/MV, and MEAS on an FV decision or an IMODE 5 MV decision are rejected | `tests/python/test_cycling.py`; local references: mpc_closedloop (IMODE 4 and 6) and hw_MHEandMPC (IMODE 4, 5, 6) match over their recorded cycles, mhe_example IMODE 5 all 50 calls (A-27) |
| A-27 | IMODE 5 with interior collocation nodes (NODES ≥ 3): the estimation window has a measurement and a prior slot at every collocation node, and terms are summed over every node after t_0. A first solve (or new values) has data at the grid points only. After a solve, a slot that had a measurement or a prior takes the solution as its prior; the slots move TIME_SHIFT intervals toward t_0; in each new interval the grid point repeats the last measurement with the previous solution at t_N as prior, and an interior node copies the grid point before it (data held like a parameter, A-15); then MEAS goes to t_{N−FDELAY}. Found by fitting mhe_example.py's 50 recorded APMonitor objectives at APMonitor's own points (all within 3.5e-5); the rule for a cycle without MEAS (last measurement repeated) is not covered by a reference | `test_mhe_window_at_interior_nodes`, `cycle_window_moves_node_slots_and_holds_data_in_the_new_interval`; `tools/reference/chain_cycles.py`: mhe_example IMODE 5 calls 1–50 agree (objective ≤ 3.4e-5 relative, UA ≤ 1.5e-7) |
| A-28 | IMODE 6, CV with TR_INIT = 1 on repeated solves: the reference trajectories of SP, SPHI and SPLO start at y(t_0) + BIAS on the first two solves and after a cold start (as TR_INIT = 2 on every solve); from the third solve on they continue from the previous solve's trajectories at the new t_0 (values at t_s for TIME_SHIFT s, in the model's collocation discretization, A-18). The adapter keeps those starts between solves. Found by solving for the trajectory start that reproduces each recorded hw_NMPC.py objective (ratios to the set point constant at 0.9048724 = the NODES = 3 collocation step for h/τ = 0.1, the exponential misses); mpc_nonlinear.py (NODES = 2) confirms the step and the restart on the second solve, which no document explains | `test_reference_trajectory_continues_with_tr_init_1`; `tools/reference/chain_cycles.py`: hw_NMPC IMODE 6 10/10 calls (worst 7.1e-6), mpc_nonlinear 59/60 (one at 1.7e-5 on an objective of 1e-4) |
| A-29 | `m.cspline(x, y, x_data, y_data)`: y = S(x) with S the cubic spline APMonitor builds through the (sorted) data: second derivatives M with M₀ = Mₙ₋₁ = 0 solving h[i-2] M[i-1] + 2(h[i-1]+h[i]) M[i] + h[i+1] M[i+1] = 6(s[i] − s[i-1]) (the natural spline has h[i-1], h[i] off the diagonal; the same for equal spacing, a first derivative that jumps at the points otherwise), continued by its first and last cubic pieces outside the data; repeated x values are an error. `gekko_rust.set_cspline(m, "natural")` selects the natural spline instead | Validated: APMonitor probes `cspline_probe.py` (equal spacing: equals scipy's natural spline to 5e-11; not-a-knot and clamped differ by 0.09 and 0.05) and `cspline_nonuniform_probe.py` (test_cspline.py's random data and a 6-point set: this system to 5e-10, the natural spline differs by 0.057 and 0.74) (docs/numerical/object-data.md); `test_splines.py::test_cspline_imode2_matches_apmonitor_and_scipy`, `::test_cspline_unequal_spacing_matches_apmonitor`, `::test_cspline_natural_on_request`; `table::tests::apmonitor_cubic_matches_the_apmonitor_probe` |
| A-30 | `m.bspline(x, y, z, tx, ty, c, data=False, kx, ky)`: z = Σ c[i·(ny−ky−1)+j] B_i(x) B_j(y) (FITPACK `bispev`), with x and y clamped to the knot span; outside it the partials are those at the clamped point (not zero). `data=True`: see A-40 | Validated: APMonitor probe (`bspline_probe.py`, 26 points) equals FITPACK `bisplev`; `test_bspline.py` ends at its variable bounds with z = −1, which needs non-zero partials outside; `test_splines.py::test_bspline_knots_imode2_matches_apmonitor_and_fitpack`, `test_bspline_knots_minimum_is_a_corner` |
| A-31 | IMODE 4 (simulation), COLDSTART < 2: when the simultaneous solve from GEKKO's starting point ends `locally_infeasible`, the adapter retries once from the interval-by-interval start of COLDSTART = 2 (`gekko_rs_solvers::sequential`), solving the same compiled model; the retry is printed in the solve log, kept in `m._rust_result.retry`, and ITERATIONS/SOLVETIME count every solve. Not GEKKO/APMonitor behaviour (APMonitor's IPOPT solves the triggering model directly); it changes only the starting point, never the problem. Not made the default start because on hw_reservoirs.py (degenerate `v12 = 0` equation, roadmap P5-F) the sequential start ends at a different trajectory than the agreeing default start (corpus check, 2026-12-07) | `test_imode4_locally_infeasible_retries_from_sequential_start` (Van der Pol on [0, 20]: first solve locally infeasible; result equals an independent implicit-Euler/Newton integration to 1e-4), `test_imode4_no_retry_when_first_solve_converges_or_coldstart_2` |
| A-32 | `m.pwl(x, y, x_data, y_data)`: y = L(x), the piecewise-linear interpolant through the data sorted by x (GEKKO sorts them), the first and last segments continued outside; repeated x values are an error. No objective terms are added: APMonitor adds Σ |x − x_i| over the interior break points and its slack form leaves the function under optimization; the owner chose the exact function (2026-12-07). A fixed input (constant or fixed parameter) evaluates the interpolant directly; an input the solver can move uses the segment form with complementarity conditions and an exact penalty (owner, 2026-12-08; [complementarity.md](../numerical/complementarity.md)), so an optimum at a break point converges; answers are local optima | Validated: APMonitor probe (`pwl_probe.py`, IMODE 2 at 25 points and fixed inputs) gives the same y values; `test_splines.py::test_pwl_imode2_matches_apmonitor_values`, `test_pwl_fixed_input`, `test_pwl_optimum_at_a_break_point`, `test_pwl_optimum_at_a_bound`, `test_pwl_smooth_term_and_kinks`, `test_pwl_nonconvex_minimum_is_a_data_point`, `test_pwl_decision_in_imode6`, `test_pwl_path_across_break_points_converges` (review R-22: paths that cross several kinks converge in at most 20 iterations, no restoration); `table::tests::piecewise_linear_matches_the_apmonitor_probe` |
| A-33 | The solver evaluates the whole model, intermediates included, at every point it accepts, so an intermediate that cannot be evaluated (domain error, e.g. `log` of a negative value) at the start is a `DomainEvaluationError` naming it, and trial points where one fails are rejected like any other domain error. If one still cannot be evaluated when the results are read (defensive: not reachable from a successful solve today), it is written back as NaN (every failing time point in dynamic modes), the others keep their solved values, `m.solve()` warns (`RuntimeWarning` naming it) and `m._rust_result.intermediates_error` holds the message. Before review R-13 the whole intermediate list was dropped, so GEKKO kept stale values (or the dynamic write-back raised `IndexError`) | `lenient_intermediates_fail_one_at_a_time` (core), `test_failing_intermediate_is_an_evaluation_error_before_solving`, `test_failed_intermediate_is_nan_not_stale`, `test_solve_report_has_no_intermediate_error_normally` |
| A-34 | IMODE 2 solved again with a different number of data rows (gekko `brain.think` after `brain.learn`): GEKKO writes only the arrays changed since the last solve, and the first of them sets the rows. An unchanged array of the old length is not data for the new rows: equal values (an FV's one value) apply to every row; a variable's values become a guess from its first value, and a CV has no measurements on that solve. An unchanged parameter with differing values stays an error. APMonitor's reported objective on such a solve (12.42 on `test_regression.py` call 2) has no formula we could reproduce, so only the values are compared | `test_estimation.py::test_imode2_rows_change_between_solves`: from APMonitor's own first-solve weights the 100 predictions equal a numpy evaluation of the network to 1e-8 and APMonitor's PRED to 1e-6 |
| A-35 | IMODE 7 builds the IMODE 4 model and integrates it (shooting.md §4): single shooting by default, multiple shooting with `m.solver_options = ['shooting multiple']`; Radau IIA by default (rtol 1e-8, atol 1e-10), `integrator rk45`, or `integrator lobatto` (GEKKO's collocation with NODES, one step per interval, the inputs held as in A-15: APMonitor's IMODE 7 gave exactly its IMODE 4 values on every probe model). Adaptive methods hold every input over an interval at its value from the interval's start (the limit of A-15 as NODES grows), recompute the algebraic variables with the new inputs at each grid point, and start from algebraic values consistent at t_0. Bounds and inequalities are checked at the grid points after t_0 (`bound_violated`), never imposed; an integration failure is `integration_failed`, never handed to a simultaneous solve | `tests/python/test_sequential.py` (APMonitor's IMODE 7 values for `lobatto`, closed forms for Radau and RK45, single = multiple shooting, held inputs on a nonuniform grid, crossed bound, rejections); `integrate.rs` and `shooting.rs` unit tests (orders, stiff and DAE closed forms, sensitivities against finite differences) |
| A-36 | IMODE 8 and 9 build the IMODE 5 and 6 problems with NODES = 2 (objective, measurement and set-point terms on the grid points only) and solve them by shooting (shooting.md §5): multiple shooting by default, `shooting single` on request; integrators as in A-35. The model's equality equations and collocation rows are replaced by integration, every other row stays. A piecewise decision (MV, STATUS = 1, MV_TYPE = 0) acts over the interval it ends, `u_k` on `(t_{k−1}, t_k]` (GEKKO's MV meaning; APMonitor's IMODE 9 and NODES = 2 trajectories, sequential-modes.json `ctl_i9`), fixed parameters as in A-35; `integrator lobatto` keeps A-15 and gives the IMODE 5/6 answer. Results are the exact-dynamics optimum, so they differ from APMonitor's (its IMODE 9 stops at 250 iterations on the probe model, objective 33.16 vs IMODE 6's 31.64). Since A-46 the multipliers are reported: `lambda_`, `z_lower`, `z_upper` belong to the IMODE 5/6 problem on the NODES = 2 transcription, recovered from the shooting solve (shooting-pins.md §5), and `m._rust_result.costates` gives each differential variable's costate on t_0 … t_N | `tests/python/test_sequential.py` IMODE 8/9 tests (true rate recovered; lobatto = IMODE 5/6 and APMonitor; closed-form trajectory and finite-difference optimality; single = multiple); `shooting_ocp.rs` unit tests |
| A-37 | `m.vsum(x)` (object `vsum`, ports `x`, `y`): y = x in IMODE 1/3; in IMODE 2 y = Σ x over the data rows, the same value in every row (examples/test_vsum.py reference: z = 15 in all six rows). In IMODE 4 to 9 it is rejected (`obj.vsum`): GEKKO documents a sum "in the time direction" but local APMonitor 1.0.3 stops on every such model probed (IMODE 4 and 7: degrees of freedom; IMODE 5 and 6: solution not found; 2026-12-11), so there is no behaviour to match. `m.max2`, `m.min2`, `m.abs2` (objects `max`, `min`, `abs`): the exact functions max(x1, x2), min(x1, x2), |x|, by slacks s1, s2 ≥ 0 with s1 · s2 = 0 (docs/numerical/complementarity.md) when an input can move, by the closed form when every input is a constant or fixed parameter. APMonitor's MPCC adds penalty terms of its own (its answers are off by about 2e-5 and OBJFCNVAL is about −2e-5 for a pure simulation); they are not reproduced, so the Rust answers are the exact ones | `tests/python/test_logic_objects.py`; references above |
| A-38 | `m.arx(p)` (object `sysaN = arx`, files `<name>.txt` with nu, ny, nb, na and `.alpha/.beta/.gamma.txt`): on the grid points k = 1 … N, y_l[k] = Σ_i α[i][l] y_l[k−i] + Σ_j Σ_q β[l][j][q] u_q[k−j] + γ_l, with every y and u before t_0 taken as 0 and y[0] its initial value; the grid index counts points, so uneven spacing does not enter. Each output uses only its own past (α is na × ny). NODES must be 2 (APMonitor: "ARX models must have NODES=2"). Probed on local APMonitor 1.0.3 (2026-12-11): five SISO cases, one MIMO case and an uneven grid, all reproduced to 1e-8 | `tests/python/test_logic_objects.py::test_arx_*` |
| A-39 | Integer variables (ADR-0017): solved by branch and bound in IMODE 1–6 whatever `SOLVER` says (APMonitor relaxes them with `SOLVER = 3`). In IMODE 7 the equations must make them whole numbers: the integrated values are checked (within `minlp_integer_tol`) and rounded, and a fractional one fails the solve, as APOPT does (probe: x′ = k, k = 2 solves; k = x with x′ = −x gives "Solution Not Found"; abs3/if3 stop on degrees of freedom). IMODE 8/9 are rejected. APOPT's option strings read: `minlp_maximum_iterations` (nodes, default 10 000), `minlp_max_iter_with_int_sol` (nodes after the first integer solution, default unlimited), `minlp_as_nlp` (1 = relaxation, reported), `minlp_branch_method` 1–4, `minlp_integer_tol` (default 1e-3: APOPT accepts 2.0005 as 2 at the root and branches at 2.002), `minlp_gap_tol` (relative to max(1, |incumbent|); default 1e-6, a nearly exhaustive search, since APOPT's default is not published), `nlp_maximum_iterations`, `minlp_print_level` (display only). An integer answer is reported at exact whole numbers (APOPT reports 2.0). Probed on local APOPT (2026-12-11): IMODE 1–7 accept integer variables and MVs; IMODE 8 and 9 stop in GEKKO (no options.json) | `tests/python/test_integer.py`, `crates/gekko-rs-solvers/tests/minlp.rs` |
| A-40 | `m.bspline(x, y, z, x_data, y_data, z_data, data=True, kx, ky, sf)`: the tensor-product spline is fitted to the grid data by Dierckx's method (FITPACK `regrid`, scipy `RectBivariateSpline(s=sf)`; GEKKO's docstring): sf = 0 interpolates, sf ≥ the polynomial patch's residual gives that patch, otherwise knots are added and the derivative jumps are smoothed until Σ (z − S)² = sf within 0.1 %. sf defaults to nx·ny·0.01 (GEKKO). APMonitor probe (local 1.0.3, 2026-12-11): APMonitor returns the least-squares polynomial patch whatever sf is and crashes (access violation) on many grids (10×10, kx = 1 or 2, sf = 1000); the Rust fit equals it where the documented fit is that patch (to 1e-11) and follows sf elsewhere (owner, 2026-12-11) | `tests/python/test_splines.py::test_bspline_data_*`, `crates/gekko-rs-core/src/grid_fit.rs` tests; [grid-smoothing.md](../numerical/grid-smoothing.md) |
| A-41 | `m.axb(A, b, x, etype, sparse)` and `m.qobj(b, A, x, otype, sparse)` are read from the files GEKKO writes (`<name>.txt` header, `.a.txt`, `.b.txt`; dense rows or 1-based `row,col,value` / `row,value` COO lines). axb adds one row `Σ_j A_ij x_j (=, ≤, ≥) b_i` per row of A; GEKKO keeps only `etype[0]`, so `<` and `<=` are both `≤` (APMonitor gives the same answer for both). qobj adds `½ xᵀA x + bᵀx` to the objective, minimized or maximized and summed with any other objective; GEKKO stores Aᵀ for qobj, which gives the same quadratic form. Both apply at every time point in a dynamic mode, like an equation or objective. | `tests/python/test_axb_qobj.py` (APMonitor 1.0.3 values from `tools/reference/probes/axb_qobj_probe.py`, confirmed by SciPy SLSQP) |
| A-42 | EV_WGT_SLOPE and CV_WGT_SLOPE (undocumented formulas, measured on APMonitor 1.0.3 with one unit of error at one grid point or collocation node at a time). For an N-point horizon the step index of grid point k is `min(k, N − 2)` (the last point weighs like the one before it), and the interior collocation nodes of step k take `k − 1`. EV_WGT_SLOPE `s` multiplies WMEAS and WMODEL at that point by `1 + s·index` (IMODE 5; IMODE 2 data rows are unweighted); CV_WGT_SLOPE `s` adds `s·index` to WSP, WSPHI and WSPLO (IMODE 6). Neither is clipped at zero, as in APMonitor. | `tests/python/test_option_coverage.py::test_ev_weight_slope`, `test_cv_weight_slope`, `test_cv_weight_slope_at_collocation_nodes`; `tools/reference/probes/weight_slope_probe.py` |
| A-43 | An MV in IMODE 1 and 3 behaves as an FV (APMonitor 1.0.3 probe): STATUS=1 makes it a decision in IMODE 3 (IMODE 1 keeps it fixed), DMAX limits the move from its value, LOWER/UPPER bound it, DCOST and COST have no effect. The same DMAX move limit now applies to an IMODE 3 FV. | `tests/python/test_option_coverage.py::test_mv_in_steady_state` |
| A-44 | SENSITIVITY=1 in IMODE 1/3: the adapter writes APMonitor's `sensitivity.txt`, `apm_sens_fv.txt`, `apm_sens_mv.txt` and `apm_sens_obj.txt` to `m.path` (formats and numbering in `python/gekko_rust/sensitivity.py`): `dx/dp = −J_x⁻¹ J_p` over the equality rows with every FV and MV held at its solved value, and the total derivative of the minimized objective. `sensitivity.htm` and `apm_sens_A_matrix.txt` are not written; other modes are rejected before solving, since APMonitor numbers their rows by its own discretization. | `tests/python/test_option_coverage.py::test_sensitivity_*`; `tools/reference/probes/sensitivity_probe.py` |
| A-45 | CVs in steady state and the default set points (APMonitor 1.0.3 probe, 2026-12-12). IMODE 1: a CV is a plain variable. IMODE 3: a CV with STATUS = 1 adds `WSP·(y − SP)²` (CV_TYPE = 2) or `WSPHI·max(0, y − SPHI) + WSPLO·max(0, SPLO − y)` (CV_TYPE = 1, ℓ₁ slacks) and `COST·y` at its one point. In IMODE 3 and 6 the defaults of SP, SPHI and SPLO are not tuning_params.rst's 0 and ±1e20 but the value the model file declares for the CV, which GEKKO writes only for a scalar VALUE (APMonitor's own default 1 for an array); the adapter freezes it on the model's first successful solve, as APMonitor keeps it. With CV_TYPE = 1 the band is [SPLO, SPHI] only when both are set; with one unset the first solve collapses it to the default and later solves use the set side with the default on the other. APMonitor fails on explicit bounds of ±1e8 and beyond, where the Rust path solves. | `tests/python/test_option_coverage.py::test_cv_in_steady_state`, `test_cv_drives_an_mv_in_imode_3`, `test_cv_default_set_points_in_imode_6`, `test_cv_default_set_point_on_repeated_solves`; `tools/reference/probes/cv_default_band_probe.py` (output identical to APMonitor's) |
| A-46 | Pins under shooting (shooting-pins.md, owner's decisions 2026-12-12). IMODE 7–9 transcribe with NODES = 2, so every GEKKO position is a grid point; a pin at an interior collocation node (NODES > 2, `node` before the last) raises `shooting.interior_pin` before solving. IMODE 8/9: a value fixed at a grid point is a fixed column or, for an eliminated state, an equality row without slack; ties, `Connection` between two variables or points and `periodic` are equality rows of the shooting NLP; a tie of a copy to itself (an FV to itself, `fix` at the same point twice) is dropped with a note in `m._rust_result.notes`. IMODE 7: freed values (`free_initial`, a freed point) must equal values fixed after t_0 plus ties, else `shooting.pins_dof` names both counts; the square system is solved by damped Newton on the shooting unknowns and a singular Jacobian (condition estimate > 1e12) fails the solve. A freed parameter in IMODE 7 is not supported. Multipliers follow ∇f + Jᵀλ − z_L + z_U = 0 for the IMODE 5/6 problem; a fixed variable reports ζ = ∂L/∂x = ∂J*/∂v as z_L = max(ζ, 0), z_U = max(−ζ, 0) in every path. APMonitor applies a pin or tie at a step's end to both nodes of the step (probe `term_ctl`: x_4 = x_5 = 1; `state_tie`: x_1 = x_4, x_2 = x_5, u_2 = u_5); we apply it to the position GEKKO names (A-20), a less constrained problem with a lower objective (13.1188 vs 15.3336, 0.333944 vs 0.360403) | `tests/python/test_sequential.py` pin tests (lobatto = our IMODE 4/5/6 and APMonitor on fv_tie, periodic_ctl, periodic_free0, mv_fix, term_mv, plain; closed forms 11.603701 and pin multiplier 23.207403; x_0 = 0.5e^{0.4} for the IMODE 7 BVP; λ against APMonitor's apm_lam.txt; rejections); `shooting_ocp.rs`, `shooting.rs`, `transcribe.rs` and `lower.rs` unit tests; tests/fixtures/reference/local/probes/shooting-*.json |
| A-47 | Free variables under shooting (shooting.md §8). A variable that no equality determines (a Param freed with `m.free(p)`, which lowering makes a variable (A-20); a `Var` that only bounds or inequalities limit) is found by a maximum matching of equalities to derivatives and algebraic variables (derivatives first, then algebraic variables in declaration order; unmatched equalities or derivatives reject the model as structurally singular). In IMODE 8/9 each free variable is a decision at every grid point, with its bounds, held over the interval it ends (`v_k` on `(t_{k−1}, t_k]`, as an MV, A-36), which is the meaning of its copies in the NODES = 2 transcription; the chosen names are reported in `m._rust_result.notes`. `integrator lobatto` gives the IMODE 5/6 answer. IMODE 7 rejects them before solving (`shooting.free_variable`), as APMonitor's "DOF must be zero" | `dae.rs` matching tests; `shooting_ocp.rs` `free_variables_are_held_decisions` (lobatto = simultaneous incl. multipliers, Radau = exact ZOH trajectory); `tests/python/test_sequential.py` free-variable tests (lobatto = IMODE 5/6; same answer as the equivalent MV; freed rate recovered from exact data; IMODE 7 rejection) |
| A-48 | Time derivatives in steady-state modes (APMonitor 1.0.3 probe, 2026-12-12). In IMODE 1, 2 and 3 every `$x` (`x.dt()`) is the constant 0, so a differential equation is its steady-state balance (IMODE 2: in every data row); `x.dt() == 1` alone is `0 = 1` and fails, as APMonitor does. Before this the Rust path rejected `$x` in IMODE 1–3 (`expr.derivative`) | `tests/python/test_option_coverage.py::test_steady_state_derivative_is_zero` (IMODE 1, 2, 3: x = p, y = x/2 as APMonitor), `::test_steady_state_derivative_alone_is_infeasible`, `::test_steady_state_then_dynamic`; `lower::tests::steady_state_derivative_is_zero`; `tools/reference/probes/steady_state_derivative_probe.py` (output identical to APMonitor's); `examples/distillation.py` against its frozen IMODE 3 reference (reference-agreement.md) |
| A-49 | MV_TYPE = 1 (APMonitor 1.0.3 probe, 2026-12-16; review N-08). Inside a step the MV is interpolated at the Gauss–Lobatto points rounded to three decimals (0.5; 0.276, 0.724; 0.173, 0.5, 0.827; …), while the collocation matrix uses the exact points. It applies to every MV, also one with STATUS = 0 and in IMODE 4 and 7, and not to a Param, FV or SV. Measured with u = 0, 1, 1 and the objective Σ u^p over the nodes after t_0: APMonitor's sums 4.6003656 and 4.40053853 (NODES = 4, p = 2, 3) equal the rounded points' 4.600352 and 4.400528 within its 1e-5 barrier offset, the exact points give 4.6000 and 4.4000; a fixed MV with x' = u reaches 1.4998534 (APMonitor and Rust) where a hold gave 1.1667. The 4 MV_TYPE = 1 cases of the review's MPC fuzz that differed by 1e-4 to 1e-3 now match | `tests/python/test_dynamic.py::test_mv_type_1_interpolates_at_rounded_lobatto_points`, `::test_mv_type_1_fixed_mv_moves_linearly_in_simulation`, `::test_imode6_mv_type_1_nodes_4_matches_apmonitor`; `transcribe::tests::mv_type_points_are_rounded_lobatto_points` |
| A-50 | Branch and bound solves the root relaxation from `minlp_root_starts` points (Rust-only option, default 4; docs/numerical/minlp.md): the user's start, the middle of the variable bounds and fixed-seed points in them; the search runs from the user's start as before and then from each other converged root with a different objective (by more than the gap), sharing the incumbent. Once two roots differ or a node relaxation falls below its parent's (proof of nonconvexity), later node and integer-fixed solves also start from the node box's middle (`minlp_node_starts`, default 2). APOPT has no such options; its active-set relaxations simply end at other local optima of nonconvex models. Measured on the review's random nonconvex MINLPs (2026-12-16, local APOPT): worse than APOPT 6/150 → 0/150 and, on 250 new seeds, 11 → 0 (node starts fixed seed 249); a third set of 250 seeds: 2 worse, 57 better; convex MINLPs (150) unchanged | `crates/gekko-rs-solvers/tests/minlp.rs::root_starts_escape_a_local_root_relaxation`, `::root_starts_keep_the_convex_answer`; `tests/python/test_integer.py::test_node_starts_reach_the_enumerated_optimum`; `lower::tests::minlp_options_set_their_fields` |
| A-51 | Opt-in multi-start of models without integer variables (`nlp_starts N` in `m.solver_options`, Rust only, default 1; docs/numerical/multistart.md). N > 1 solves IMODE 1–6 models from the user's start, the middle of each variable's sampling interval (its bounds; a free side x0 ∓ 10·max(1, \|x0\|)) and fixed-seed points in it, and keeps the user's answer unless another start converges lower by more than 1e-6·max(1, \|f\|); ITERATIONS is the total, `m._rust_result.multistart` lists the starts; integer models refuse N > 1 (use A-50's options). Reason: the filter method and APMonitor's solvers are local and land on different minima of nonconvex models from the same start; reproducing APMonitor's initialization (slacks from 0, 1 % pull-in of out-of-bounds starts, quality-function μ; first iteration identical to IPOPT on a probe) did not reduce the cases where APMonitor is better on new seeds (9 → 10 of 400). Measured 2026-12-16 (local IPOPT): random NLPs 0–599 not as good 14 → 5 (N = 4) → 2 (N = 8); Global_Optimization start grid 7 → 0 | `crates/gekko-rs-solvers/tests/multistart.rs`; `tests/python/test_multistart.py`; `lower::tests::nlp_starts_is_read_and_refused_on_integer_models` |
| OQ-1 | How to obtain object data (`pwl`, `cspline`, …) without reading `_path` files | ADR-0009 |
| OQ-2 | Whether to accept `remote=True` models (constructor already contacted server) | Resolved (Phase 3): rejected before solving with `model.remote_true` and the hint `GEKKO(remote=False)`; `test_unsupported_features_raise_before_solving` |
| OQ-3 | How `MEAS` / `FSTATUS` / `TIME_SHIFT` interact on cycling for MHE | **Resolved (Phase 7)** by A-26 and A-27 against the recorded mhe_example, hw_MHEandMPC and mpc_closedloop cycles; MEAS where no reference shows its effect (steady state, SV, FV decision, IMODE 5 MV decision) stays rejected |
| OQ-4 | Data-file formats for `axb`, `qobj`, `state_space`, `arx`, `bspline` (names are confirmed) | Specify when each object is scheduled |
