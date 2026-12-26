# Hindley-Milner Compiler, Type Inferencer & Tracing-GC Bytecode VM

A complete, zero-dependency pure-Python implementation of a statically-typed functional programming language featuring a Pratt/recursive-descent parser, Hindley-Milner type inference (Algorithm W), constant folding & peephole bytecode optimization, lexical upvalue closures, tail-call optimization, and a stack-based VM with a tracing Mark-and-Sweep garbage collector.

## Architecture

1. **Lexer & Pratt / Recursive-Descent Parser**
   - Supports integers, floats, booleans, strings, lists, tuples, `let`, `let rec`, curried `fun` lambdas, `if/then/else`, short-circuiting `&&`/`||`, unary/binary arithmetic & list operators (`::`, `@`, `++`, float ops `+.`/`-.`/`*.`/`/.`), and ML-style left-associative function application juxtaposition (`f x y`).
   - Tracks source `Span(line, col)` on every token and AST node for accurate diagnostics.

2. **Hindley-Milner Type Inference (Algorithm W)**
   - Implements type variables (`TVar`), primitive constructors (`TCon`), type applications (`TApp` for functions `->`, lists `[a]`, tuples), and polymorphic `Scheme`s.
   - Full unification with occurs check (rejecting infinite types like `fun x -> x x` and the untyped Y-combinator), substitution composition, and let-polymorphism generalization/instantiation (including polymorphic recursion-bound functions like `map`, `filter`, `fold`).

3. **Optimizer & Bytecode Compiler**
   - **AST Constant Folding**: folds constant integer, float, boolean, and string expressions plus dead constant `if` branches.
   - **Lexical Upvalue Capture**: compiles nested closures with open/closed upvalue descriptors (`UpvalueDesc(is_local, index)`) and stack-frame `SLIDE` closing so escaping closures remain valid after defining frames return.
   - **Peephole Optimizer**: threads jump-to-jump chains, eliminates redundant jumps/double negations/`LOAD_CONST; POP`, fuses `NOT; JUMP_IF_FALSE -> JUMP_IF_TRUE` and consecutive `SLIDE` ops, and rewrites tail calls (`CALL; RETURN` / `CALL; JUMP->RETURN`) to `TAIL_CALL`.

4. **Stack-Based Bytecode VM & Tracing Mark-and-Sweep GC**
   - Manages heap-allocated `ObjString`, `ObjList`, `ObjTuple`, `ObjUpvalue`, `ObjClosure`, and `ObjNative` objects through `ManagedHeap`.
   - Iterative worklist Mark-and-Sweep traces all live roots (operand stack, active call-frame closures, open upvalues, global builtins), sweeps unreachable allocations, adapts the next GC threshold, and records `GCStats` telemetry (`total_allocated`, `total_collected`, `collections`, `peak_live`, `live_objects`).

## Running the Verification Suite

```bash
python3 hm_bytecode_vm.py
```

### Verified Output

```text
========================================================================
Hindley-Milner Compiler, Algorithm W, & Tracing-GC Bytecode VM Suite
========================================================================

[1] Hindley-Milner Type Inference (Algorithm W) & Let-Polymorphism
  PASS  id       :: forall a. a -> a
  PASS  compose  :: forall a b c. (a -> b) -> (c -> a) -> c -> b
  PASS  map      :: forall a b. (a -> b) -> [a] -> [b]
  PASS  filter   :: forall a. (a -> Bool) -> [a] -> [a]
  PASS  fold     :: forall a b. (a -> b -> a) -> a -> [b] -> a
  PASS  let-polymorphism runtime -> (24, ['11', '12', '13'], (42, 'ok', True, 3.5))
        inferred type: (Int, [String], (Int, String, Bool, Float))

[2] Recursive Quicksort & Fibonacci
  PASS  quicksort -> [1, 3, 9, 10, 15, 27, 38, 43, 43, 82, 99] :: [Int]
  PASS  fib(15)=610, tail-recursive fib(35)=9227465 (TCO sites: 1)

[3] Nested Closures, Escaping Upvalues, & Currying
  PASS  4-level nested escaping closures & currying -> (40, 43, 24, 48)

[4] Constant Folding & Peephole Optimization Verification
  PASS  semantics preserved (39, 'yes!', 12.0, 500); instructions 71 -> 35 (folded=13, branches=1, peephole=4, tco=1)

[5] Type Error Rejection (Occurs Check & Mismatches)
  PASS  rejected [occurs-check self-app]: TypeError at line 1, col 10: Occurs check failed (infinite type): t1 occurs in t1 -> t2
  PASS  rejected [occurs-check Y-comb]: TypeError at line 1, col 23: Occurs check failed (infinite type): t3 occurs in t3 -> t5
  PASS  rejected [int + bool mismatch]: TypeError at line 1, col 3: Type mismatch: cannot unify Int with Bool
  PASS  rejected [non-bool if cond]: TypeError at line 1, col 4: Type mismatch: cannot unify Int with Bool
  PASS  rejected [branch type mismatch]: TypeError at line 1, col 1: Type mismatch: cannot unify Int with String
  PASS  rejected [heterogeneous list]: TypeError at line 1, col 8: Type mismatch: cannot unify Int with String
  PASS  rejected [calling non-function]: TypeError at line 1, col 1: Type mismatch: cannot unify Int with Int -> t1
  PASS  rejected [unbound variable]: TypeError at line 1, col 1: Unbound variable 'x'

[6] Tracing Mark-and-Sweep Garbage Collector Stress Test
  PASS  stress(2500) = 3126250 | allocated=22515, collected=22505, cycles=209, peak_live=128, final_live=10

========================================================================
ALL 6 VERIFICATION SUITES PASSED in 0.170s
========================================================================
```
