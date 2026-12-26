# Hindley-Milner Compiler, Type Inferencer & Tracing-GC Bytecode VM

A zero-dependency pure-Python implementation of a statically-typed functional programming language featuring a Pratt and recursive-descent parser, Hindley-Milner type inference (Algorithm W), constant folding and peephole bytecode optimization, a readable bytecode disassembler, lexical upvalue closures, tail-call optimization, structured runtime stack traces, and a stack-based VM with a tracing Mark-and-Sweep garbage collector.

## Architecture

1. **Lexer & Pratt / Recursive-Descent Parser**
   - Supports integers, floats, booleans, strings, lists, tuples, `let`, `let rec`, curried `fun` lambdas, `if/then/else`, short-circuiting `&&`/`||`, unary/binary arithmetic and list operators (`::`, `@`, `++`, float ops `+.`/`-.`/`*.`/`/.`), and ML-style left-associative function application (`f x y`).
   - Tracks source `Span(line, col)` on every token and AST node for type errors and runtime tracebacks.

2. **Hindley-Milner Type Inference (Algorithm W)**
   - Implements type variables (`TVar`), primitive constructors (`TCon`), type applications (`TApp` for functions `->`, lists `[a]`, tuples), and polymorphic `Scheme`s.
   - Full unification with occurs check (rejecting infinite types like `fun x -> x x` and the untyped Y-combinator), substitution composition, and let-polymorphism generalization/instantiation.

3. **Optimizer, Bytecode Compiler & Disassembler**
   - **AST Constant Folding**: folds constant integer, float, boolean, and string expressions plus constant `if` branches.
   - **Lexical Upvalue Capture**: compiles nested closures with open/closed upvalue descriptors (`UpvalueDesc(is_local, index)`) and stack-frame `SLIDE` closing so escaping closures remain valid after defining frames return.
   - **Peephole Optimizer**: threads jump chains, eliminates redundant jumps, double negations, and `LOAD_CONST; POP` pairs, fuses `NOT; JUMP_IF_FALSE` into `JUMP_IF_TRUE` and consecutive `SLIDE` ops, and rewrites tail calls (`CALL; RETURN` or `CALL; JUMP->RETURN`) into `TAIL_CALL`.
   - **Bytecode Disassembler (`disassemble`)**: formats `CodeObject` instructions with offsets, source line numbers, opcodes, resolved constants, jump targets, upvalue bindings, and nested closures.

4. **Stack-Based Bytecode VM, Stack Traces & Tracing GC**
   - Manages heap-allocated `ObjString`, `ObjList`, `ObjTuple`, `ObjUpvalue`, `ObjClosure`, and `ObjNative` objects through `ManagedHeap`.
   - Iterative worklist Mark-and-Sweep traces all live roots (operand stack, active call-frame closures, open upvalues, global builtins), sweeps unreachable allocations, adapts the next GC threshold, and records `GCStats` telemetry.
   - Captures structured `StackFrameInfo` tracebacks (function name, source line, instruction pointer, and opcode) on runtime errors such as division by zero or calling `head`/`tail` on an empty list.

## Usage

```bash
python3 hm_bytecode_vm.py
python3 hm_bytecode_vm.py --eval "fun f g x -> f (g x)" --type-only
python3 hm_bytecode_vm.py --eval "let rec fact n = if n <= 1 then 1 else n * fact (n - 1) in fact 6" --disasm
```

## Verification Output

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

[7] Bytecode Disassembler Verification
  PASS  disassembled <main> + fact (25 lines, nested closures & jump targets resolved)

[8] Structured Runtime Stack Traces on Deep Recursive Errors
  PASS  division-by-zero stack trace (7 frames): <main> -> descend -> descend -> descend -> descend -> descend -> safe_div/b
  PASS  empty-list head stack trace (5 frames): <main> -> peel/xs -> peel/xs -> peel/xs -> <native head>

========================================================================
ALL 8 VERIFICATION SUITES PASSED in 0.171s
========================================================================
```
