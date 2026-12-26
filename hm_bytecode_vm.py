#!/usr/bin/env python3
"""
Hindley-Milner Statically-Typed Functional Language Compiler,
Type Inferencer (Algorithm W), Bytecode Optimizer, Disassembler, and Stack VM
with Tracing Mark-and-Sweep Garbage Collector.

Zero external dependencies, pure Python 3.12+.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum, auto
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple


@dataclass(frozen=True)
class Span:
    line: int
    col: int

    def __str__(self) -> str:
        return f"line {self.line}, col {self.col}"


class LexError(Exception):
    def __init__(self, msg: str, span: Span):
        super().__init__(f"LexError at {span}: {msg}")
        self.span = span


class ParseError(Exception):
    def __init__(self, msg: str, span: Span):
        super().__init__(f"ParseError at {span}: {msg}")
        self.span = span


class HMTypeError(Exception):
    def __init__(self, msg: str, span: Optional[Span] = None):
        prefix = f"TypeError at {span}: " if span else "TypeError: "
        super().__init__(prefix + msg)
        self.span = span


class CompileError(Exception):
    pass


@dataclass(frozen=True)
class StackFrameInfo:
    func_name: str
    line: int
    ip: int
    opcode: str


class VMRuntimeError(Exception):
    def __init__(self, msg: str, traceback: Optional[Sequence[StackFrameInfo]] = None):
        self.error_message = msg
        self.traceback: List[StackFrameInfo] = list(traceback) if traceback else []
        super().__init__(self.format_error())

    def format_error(self) -> str:
        if not self.traceback:
            return f"RuntimeError: {self.error_message}"
        lines = ["Traceback (most recent call last):"]
        for frame in self.traceback:
            loc = f"line {frame.line}" if frame.line > 0 else "line ?"
            lines.append(f"  at {frame.func_name} ({loc}, ip={frame.ip:04d}, op={frame.opcode})")
        lines.append(f"RuntimeError: {self.error_message}")
        return "\n".join(lines)


class TokKind(Enum):
    INT = auto()
    FLOAT = auto()
    BOOL = auto()
    STRING = auto()
    IDENT = auto()

    LET = auto()
    REC = auto()
    IN = auto()
    FUN = auto()
    IF = auto()
    THEN = auto()
    ELSE = auto()
    NOT = auto()

    LPAREN = auto()
    RPAREN = auto()
    LBRACKET = auto()
    RBRACKET = auto()
    COMMA = auto()
    ARROW = auto()
    EQ_ASSIGN = auto()

    PLUS = auto()
    MINUS = auto()
    STAR = auto()
    SLASH = auto()
    PERCENT = auto()
    FPLUS = auto()
    FMINUS = auto()
    FSTAR = auto()
    FSLASH = auto()
    CONCAT = auto()
    CONS = auto()
    APPEND = auto()
    EQ = auto()
    NEQ = auto()
    LT = auto()
    LE = auto()
    GT = auto()
    GE = auto()
    FLT = auto()
    FLE = auto()
    FGT = auto()
    FGE = auto()
    AND = auto()
    OR = auto()

    EOF = auto()


KEYWORDS: Dict[str, TokKind] = {
    "let": TokKind.LET,
    "rec": TokKind.REC,
    "in": TokKind.IN,
    "fun": TokKind.FUN,
    "if": TokKind.IF,
    "then": TokKind.THEN,
    "else": TokKind.ELSE,
    "not": TokKind.NOT,
    "true": TokKind.BOOL,
    "false": TokKind.BOOL,
}


@dataclass(frozen=True)
class Token:
    kind: TokKind
    value: Any
    span: Span


class Lexer:
    def __init__(self, src: str):
        self.src = src
        self.pos = 0
        self.line = 1
        self.col = 1
        self.n = len(src)

    def _peek(self, offset: int = 0) -> str:
        idx = self.pos + offset
        return self.src[idx] if idx < self.n else ""

    def _advance(self) -> str:
        ch = self.src[self.pos]
        self.pos += 1
        if ch == "\n":
            self.line += 1
            self.col = 1
        else:
            self.col += 1
        return ch

    def _skip_ws_and_comments(self) -> None:
        while self.pos < self.n:
            ch = self._peek()
            if ch in " \t\r\n":
                self._advance()
            elif ch == "#" or (ch == "/" and self._peek(1) == "/"):
                while self.pos < self.n and self._peek() != "\n":
                    self._advance()
            else:
                break

    def tokenize(self) -> List[Token]:
        tokens: List[Token] = []
        while True:
            self._skip_ws_and_comments()
            span = Span(self.line, self.col)
            if self.pos >= self.n:
                tokens.append(Token(TokKind.EOF, None, span))
                return tokens

            ch = self._peek()

            if ch.isdigit():
                start = self.pos
                while self._peek().isdigit():
                    self._advance()
                is_float = False
                if self._peek() == "." and self._peek(1).isdigit():
                    is_float = True
                    self._advance()
                    while self._peek().isdigit():
                        self._advance()
                text = self.src[start:self.pos]
                if is_float:
                    tokens.append(Token(TokKind.FLOAT, float(text), span))
                else:
                    tokens.append(Token(TokKind.INT, int(text), span))
                continue

            if ch.isalpha() or ch == "_":
                start = self.pos
                while (c := self._peek()) and (c.isalnum() or c in "_'"):
                    self._advance()
                text = self.src[start:self.pos]
                kind = KEYWORDS.get(text, TokKind.IDENT)
                val: Any = (text == "true") if kind == TokKind.BOOL else text
                tokens.append(Token(kind, val, span))
                continue

            if ch == '"':
                self._advance()
                chars: List[str] = []
                while self.pos < self.n and self._peek() != '"':
                    c = self._advance()
                    if c == "\\":
                        if self.pos >= self.n:
                            raise LexError("Unterminated escape sequence", span)
                        esc = self._advance()
                        escape_map = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}
                        chars.append(escape_map.get(esc, esc))
                    else:
                        chars.append(c)
                if self.pos >= self.n:
                    raise LexError("Unterminated string literal", span)
                self._advance()
                tokens.append(Token(TokKind.STRING, "".join(chars), span))
                continue

            three = self.src[self.pos:self.pos + 3]
            if three == "<=.":
                for _ in range(3):
                    self._advance()
                tokens.append(Token(TokKind.FLE, three, span))
                continue
            if three == ">=.":
                for _ in range(3):
                    self._advance()
                tokens.append(Token(TokKind.FGE, three, span))
                continue

            two = self.src[self.pos:self.pos + 2]
            two_map = {
                "->": TokKind.ARROW,
                "==": TokKind.EQ,
                "!=": TokKind.NEQ,
                "<=": TokKind.LE,
                ">=": TokKind.GE,
                "&&": TokKind.AND,
                "||": TokKind.OR,
                "::": TokKind.CONS,
                "++": TokKind.CONCAT,
                "+.": TokKind.FPLUS,
                "-.": TokKind.FMINUS,
                "*.": TokKind.FSTAR,
                "/.": TokKind.FSLASH,
                "<.": TokKind.FLT,
                ">.": TokKind.FGT,
            }
            if two in two_map:
                self._advance()
                self._advance()
                tokens.append(Token(two_map[two], two, span))
                continue

            one_map = {
                "(": TokKind.LPAREN,
                ")": TokKind.RPAREN,
                "[": TokKind.LBRACKET,
                "]": TokKind.RBRACKET,
                ",": TokKind.COMMA,
                "=": TokKind.EQ_ASSIGN,
                "+": TokKind.PLUS,
                "-": TokKind.MINUS,
                "*": TokKind.STAR,
                "/": TokKind.SLASH,
                "%": TokKind.PERCENT,
                "@": TokKind.APPEND,
                "<": TokKind.LT,
                ">": TokKind.GT,
            }
            if ch in one_map:
                self._advance()
                tokens.append(Token(one_map[ch], ch, span))
                continue

            raise LexError(f"Unexpected character {ch!r}", span)


class Expr:
    span: Span


@dataclass(frozen=True)
class IntLit(Expr):
    value: int
    span: Span


@dataclass(frozen=True)
class FloatLit(Expr):
    value: float
    span: Span


@dataclass(frozen=True)
class BoolLit(Expr):
    value: bool
    span: Span


@dataclass(frozen=True)
class StrLit(Expr):
    value: str
    span: Span


@dataclass(frozen=True)
class ListLit(Expr):
    elements: Tuple[Expr, ...]
    span: Span


@dataclass(frozen=True)
class TupleLit(Expr):
    elements: Tuple[Expr, ...]
    span: Span


@dataclass(frozen=True)
class Var(Expr):
    name: str
    span: Span


@dataclass(frozen=True)
class UnaryOp(Expr):
    op: str
    operand: Expr
    span: Span


@dataclass(frozen=True)
class BinOp(Expr):
    op: str
    left: Expr
    right: Expr
    span: Span


@dataclass(frozen=True)
class IfExpr(Expr):
    cond: Expr
    then_branch: Expr
    else_branch: Expr
    span: Span


@dataclass(frozen=True)
class FunExpr(Expr):
    param: str
    body: Expr
    span: Span


@dataclass(frozen=True)
class AppExpr(Expr):
    func: Expr
    arg: Expr
    span: Span


@dataclass(frozen=True)
class LetExpr(Expr):
    name: str
    value: Expr
    body: Expr
    span: Span


@dataclass(frozen=True)
class LetRecExpr(Expr):
    name: str
    value: Expr
    body: Expr
    span: Span


# (left_binding_power, right_binding_power, operator)
INFIX_BP: Dict[TokKind, Tuple[int, int, str]] = {
    TokKind.OR:      (10, 11, "||"),
    TokKind.AND:     (20, 21, "&&"),
    TokKind.EQ:      (30, 31, "=="),
    TokKind.NEQ:     (30, 31, "!="),
    TokKind.LT:      (30, 31, "<"),
    TokKind.LE:      (30, 31, "<="),
    TokKind.GT:      (30, 31, ">"),
    TokKind.GE:      (30, 31, ">="),
    TokKind.FLT:     (30, 31, "<."),
    TokKind.FLE:     (30, 31, "<=."),
    TokKind.FGT:     (30, 31, ">."),
    TokKind.FGE:     (30, 31, ">=."),
    TokKind.CONS:    (41, 40, "::"),
    TokKind.APPEND:  (41, 40, "@"),
    TokKind.PLUS:    (50, 51, "+"),
    TokKind.MINUS:   (50, 51, "-"),
    TokKind.FPLUS:   (50, 51, "+."),
    TokKind.FMINUS:  (50, 51, "-."),
    TokKind.CONCAT:  (50, 51, "++"),
    TokKind.STAR:    (60, 61, "*"),
    TokKind.SLASH:   (60, 61, "/"),
    TokKind.PERCENT: (60, 61, "%"),
    TokKind.FSTAR:   (60, 61, "*."),
    TokKind.FSLASH:  (60, 61, "/."),
}

PREFIX_BP = 70
APP_LBP = 80
APP_RBP = 81

ATOM_STARTERS: Set[TokKind] = {
    TokKind.INT,
    TokKind.FLOAT,
    TokKind.BOOL,
    TokKind.STRING,
    TokKind.IDENT,
    TokKind.LPAREN,
    TokKind.LBRACKET,
}


class Parser:
    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.pos = 0

    def _peek(self, offset: int = 0) -> Token:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def _advance(self) -> Token:
        tok = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def _expect(self, kind: TokKind, msg: Optional[str] = None) -> Token:
        tok = self._peek()
        if tok.kind != kind:
            raise ParseError(msg or f"Expected {kind.name}, got {tok.kind.name} ({tok.value!r})", tok.span)
        return self._advance()

    def parse(self) -> Expr:
        expr = self._parse_expr(0)
        if self._peek().kind != TokKind.EOF:
            tok = self._peek()
            raise ParseError(f"Unexpected trailing token {tok.kind.name} ({tok.value!r})", tok.span)
        return expr

    def _parse_expr(self, min_bp: int) -> Expr:
        lhs = self._parse_prefix()

        while True:
            tok = self._peek()
            if tok.kind in ATOM_STARTERS and APP_LBP >= min_bp:
                arg = self._parse_atom()
                lhs = AppExpr(lhs, arg, lhs.span)
                continue

            if tok.kind in INFIX_BP:
                lbp, rbp, op = INFIX_BP[tok.kind]
                if lbp < min_bp:
                    break
                self._advance()
                rhs = self._parse_expr(rbp)
                lhs = BinOp(op, lhs, rhs, tok.span)
                continue

            break

        return lhs

    def _parse_prefix(self) -> Expr:
        tok = self._peek()

        if tok.kind == TokKind.LET:
            return self._parse_let()
        if tok.kind == TokKind.FUN:
            return self._parse_fun()
        if tok.kind == TokKind.IF:
            return self._parse_if()
        if tok.kind in (TokKind.MINUS, TokKind.FMINUS, TokKind.NOT):
            self._advance()
            op = "-" if tok.kind == TokKind.MINUS else ("-." if tok.kind == TokKind.FMINUS else "not")
            operand = self._parse_expr(PREFIX_BP)
            return UnaryOp(op, operand, tok.span)

        return self._parse_atom()

    def _parse_atom(self) -> Expr:
        tok = self._peek()

        if tok.kind == TokKind.INT:
            self._advance()
            return IntLit(tok.value, tok.span)
        if tok.kind == TokKind.FLOAT:
            self._advance()
            return FloatLit(tok.value, tok.span)
        if tok.kind == TokKind.BOOL:
            self._advance()
            return BoolLit(tok.value, tok.span)
        if tok.kind == TokKind.STRING:
            self._advance()
            return StrLit(tok.value, tok.span)
        if tok.kind == TokKind.IDENT:
            self._advance()
            return Var(tok.value, tok.span)

        if tok.kind == TokKind.LPAREN:
            self._advance()
            if self._peek().kind == TokKind.RPAREN:
                self._advance()
                return TupleLit((), tok.span)
            first = self._parse_expr(0)
            if self._peek().kind == TokKind.COMMA:
                elems = [first]
                while self._peek().kind == TokKind.COMMA:
                    self._advance()
                    elems.append(self._parse_expr(0))
                self._expect(TokKind.RPAREN, "Expected ')' after tuple elements")
                return TupleLit(tuple(elems), tok.span)
            self._expect(TokKind.RPAREN, "Expected ')' after parenthesized expression")
            return first

        if tok.kind == TokKind.LBRACKET:
            self._advance()
            elems: List[Expr] = []
            if self._peek().kind != TokKind.RBRACKET:
                elems.append(self._parse_expr(0))
                while self._peek().kind == TokKind.COMMA:
                    self._advance()
                    if self._peek().kind == TokKind.RBRACKET:
                        break
                    elems.append(self._parse_expr(0))
            self._expect(TokKind.RBRACKET, "Expected ']' after list literal")
            return ListLit(tuple(elems), tok.span)

        raise ParseError(f"Expected expression, got {tok.kind.name} ({tok.value!r})", tok.span)

    def _parse_let(self) -> Expr:
        let_tok = self._expect(TokKind.LET)
        is_rec = False
        if self._peek().kind == TokKind.REC:
            self._advance()
            is_rec = True

        name_tok = self._expect(TokKind.IDENT, "Expected identifier after 'let'")
        params: List[Tuple[str, Span]] = []
        while self._peek().kind == TokKind.IDENT:
            ptok = self._advance()
            params.append((ptok.value, ptok.span))

        self._expect(TokKind.EQ_ASSIGN, "Expected '=' in let binding")
        val_expr = self._parse_expr(0)
        for pname, pspan in reversed(params):
            val_expr = FunExpr(pname, val_expr, pspan)

        self._expect(TokKind.IN, "Expected 'in' after let binding value")
        body_expr = self._parse_expr(0)

        if is_rec:
            return LetRecExpr(name_tok.value, val_expr, body_expr, let_tok.span)
        return LetExpr(name_tok.value, val_expr, body_expr, let_tok.span)

    def _parse_fun(self) -> Expr:
        fun_tok = self._expect(TokKind.FUN)
        params: List[Tuple[str, Span]] = []
        first_p = self._expect(TokKind.IDENT, "Expected parameter name after 'fun'")
        params.append((first_p.value, first_p.span))
        while self._peek().kind == TokKind.IDENT:
            ptok = self._advance()
            params.append((ptok.value, ptok.span))
        self._expect(TokKind.ARROW, "Expected '->' after fun parameters")
        body = self._parse_expr(0)
        expr: Expr = body
        for pname, pspan in reversed(params):
            expr = FunExpr(pname, expr, fun_tok.span if pspan == first_p.span else pspan)
        return expr

    def _parse_if(self) -> Expr:
        if_tok = self._expect(TokKind.IF)
        cond = self._parse_expr(0)
        self._expect(TokKind.THEN, "Expected 'then' in if expression")
        then_branch = self._parse_expr(0)
        self._expect(TokKind.ELSE, "Expected 'else' in if expression")
        else_branch = self._parse_expr(0)
        return IfExpr(cond, then_branch, else_branch, if_tok.span)


def parse_source(src: str) -> Expr:
    return Parser(Lexer(src).tokenize()).parse()


class Type:
    pass


@dataclass(frozen=True)
class TVar(Type):
    name: str


@dataclass(frozen=True)
class TCon(Type):
    name: str


@dataclass(frozen=True)
class TApp(Type):
    name: str
    args: Tuple[Type, ...]


TInt = TCon("Int")
TFloat = TCon("Float")
TBool = TCon("Bool")
TString = TCon("String")
TUnit = TCon("Unit")


def t_fun(arg: Type, ret: Type) -> TApp:
    return TApp("->", (arg, ret))


def t_list(elem: Type) -> TApp:
    return TApp("List", (elem,))


def t_tuple(elems: Sequence[Type]) -> Type:
    if len(elems) == 0:
        return TUnit
    return TApp("Tuple", tuple(elems))


@dataclass(frozen=True)
class Scheme:
    quantified: Tuple[str, ...]
    typ: Type


Subst = Dict[str, Type]
TypeEnv = Dict[str, Scheme]


def free_type_vars_type(t: Type) -> Set[str]:
    if isinstance(t, TVar):
        return {t.name}
    if isinstance(t, TCon):
        return set()
    if isinstance(t, TApp):
        out: Set[str] = set()
        for a in t.args:
            out |= free_type_vars_type(a)
        return out
    return set()


def free_type_vars_scheme(s: Scheme) -> Set[str]:
    return free_type_vars_type(s.typ) - set(s.quantified)


def free_type_vars_env(env: TypeEnv) -> Set[str]:
    out: Set[str] = set()
    for scheme in env.values():
        out |= free_type_vars_scheme(scheme)
    return out


def apply_subst_type(subst: Subst, t: Type) -> Type:
    if isinstance(t, TVar):
        if t.name in subst:
            return apply_subst_type(subst, subst[t.name])
        return t
    if isinstance(t, TCon):
        return t
    if isinstance(t, TApp):
        return TApp(t.name, tuple(apply_subst_type(subst, a) for a in t.args))
    return t


def apply_subst_scheme(subst: Subst, s: Scheme) -> Scheme:
    filtered = {k: v for k, v in subst.items() if k not in s.quantified}
    return Scheme(s.quantified, apply_subst_type(filtered, s.typ))


def apply_subst_env(subst: Subst, env: TypeEnv) -> TypeEnv:
    return {k: apply_subst_scheme(subst, v) for k, v in env.items()}


def compose_subst(s1: Subst, s2: Subst) -> Subst:
    """Apply s1 after s2."""
    out = {k: apply_subst_type(s1, v) for k, v in s2.items()}
    out.update(s1)
    return out


def format_type(t: Type, canonicalize: bool = True) -> str:
    """Pretty-print a Hindley-Milner type with canonical alpha-renamed variables."""
    mapping: Dict[str, str] = {}

    def rename(name: str) -> str:
        if not canonicalize:
            return name
        if name not in mapping:
            idx = len(mapping)
            letter = chr(ord("a") + (idx % 26))
            suffix = "" if idx < 26 else str(idx // 26)
            mapping[name] = f"{letter}{suffix}"
        return mapping[name]

    def fmt(node: Type, is_fun_lhs: bool = False) -> str:
        if isinstance(node, TVar):
            return rename(node.name)
        if isinstance(node, TCon):
            return node.name
        if isinstance(node, TApp):
            if node.name == "->":
                lhs = fmt(node.args[0], is_fun_lhs=True)
                rhs = fmt(node.args[1], is_fun_lhs=False)
                s = f"{lhs} -> {rhs}"
                return f"({s})" if is_fun_lhs else s
            if node.name == "List":
                return f"[{fmt(node.args[0])}]"
            if node.name == "Tuple":
                return "(" + ", ".join(fmt(a) for a in node.args) + ")"
            return f"{node.name}<" + ", ".join(fmt(a) for a in node.args) + ">"
        return str(node)

    return fmt(t)


def format_scheme(s: Scheme) -> str:
    ftvs = free_type_vars_type(s.typ)
    qvars = [v for v in s.quantified if v in ftvs]
    mapping: Dict[str, str] = {}
    ordered_vars: List[str] = []

    def collect(node: Type) -> None:
        if isinstance(node, TVar):
            if node.name not in mapping:
                idx = len(mapping)
                letter = chr(ord("a") + (idx % 26))
                suffix = "" if idx < 26 else str(idx // 26)
                mapping[node.name] = f"{letter}{suffix}"
                ordered_vars.append(node.name)
        elif isinstance(node, TApp):
            for a in node.args:
                collect(a)

    collect(s.typ)
    renamed_subst: Subst = {k: TVar(v) for k, v in mapping.items()}
    body_str = format_type(apply_subst_type(renamed_subst, s.typ), canonicalize=False)
    shown_q = [mapping[v] for v in ordered_vars if v in qvars]
    if shown_q:
        return f"forall {' '.join(shown_q)}. {body_str}"
    return body_str


class TypeInferencer:
    """Algorithm W Hindley-Milner type inferencer."""

    def __init__(self) -> None:
        self._counter = 0

    def fresh_var(self) -> TVar:
        self._counter += 1
        return TVar(f"t{self._counter}")

    def instantiate(self, scheme: Scheme) -> Type:
        subst: Subst = {v: self.fresh_var() for v in scheme.quantified}
        return apply_subst_type(subst, scheme.typ)

    def generalize(self, env: TypeEnv, t: Type) -> Scheme:
        qvars = sorted(free_type_vars_type(t) - free_type_vars_env(env))
        return Scheme(tuple(qvars), t)

    def _bind(self, var_name: str, t: Type, span: Optional[Span]) -> Subst:
        if isinstance(t, TVar) and t.name == var_name:
            return {}
        if var_name in free_type_vars_type(t):
            raise HMTypeError(
                f"Occurs check failed (infinite type): {var_name} occurs in {format_type(t, canonicalize=False)}",
                span,
            )
        return {var_name: t}

    def unify(self, t1: Type, t2: Type, span: Optional[Span] = None) -> Subst:
        if isinstance(t1, TVar):
            return self._bind(t1.name, t2, span)
        if isinstance(t2, TVar):
            return self._bind(t2.name, t1, span)
        if isinstance(t1, TCon) and isinstance(t2, TCon):
            if t1.name == t2.name:
                return {}
            raise HMTypeError(f"Type mismatch: cannot unify {t1.name} with {t2.name}", span)
        if isinstance(t1, TApp) and isinstance(t2, TApp):
            if t1.name != t2.name or len(t1.args) != len(t2.args):
                raise HMTypeError(
                    f"Type mismatch: cannot unify {format_type(t1, False)} with {format_type(t2, False)}",
                    span,
                )
            subst: Subst = {}
            for a1, a2 in zip(t1.args, t2.args):
                s = self.unify(apply_subst_type(subst, a1), apply_subst_type(subst, a2), span)
                subst = compose_subst(s, subst)
            return subst
        raise HMTypeError(
            f"Type mismatch: cannot unify {format_type(t1, False)} with {format_type(t2, False)}",
            span,
        )

    def _binop_type(self, op: str) -> Type:
        if op in ("+", "-", "*", "/", "%"):
            return t_fun(TInt, t_fun(TInt, TInt))
        if op in ("+.", "-.", "*.", "/."):
            return t_fun(TFloat, t_fun(TFloat, TFloat))
        if op == "++":
            return t_fun(TString, t_fun(TString, TString))
        if op in ("<", "<=", ">", ">="):
            return t_fun(TInt, t_fun(TInt, TBool))
        if op in ("<.", "<=.", ">.", ">=."):
            return t_fun(TFloat, t_fun(TFloat, TBool))
        if op in ("&&", "||"):
            return t_fun(TBool, t_fun(TBool, TBool))
        if op in ("==", "!="):
            a = self.fresh_var()
            return t_fun(a, t_fun(a, TBool))
        if op == "::":
            a = self.fresh_var()
            return t_fun(a, t_fun(t_list(a), t_list(a)))
        if op == "@":
            a = self.fresh_var()
            return t_fun(t_list(a), t_fun(t_list(a), t_list(a)))
        raise HMTypeError(f"Unknown binary operator {op!r}")

    def infer(self, env: TypeEnv, expr: Expr) -> Tuple[Subst, Type]:
        if isinstance(expr, IntLit):
            return {}, TInt
        if isinstance(expr, FloatLit):
            return {}, TFloat
        if isinstance(expr, BoolLit):
            return {}, TBool
        if isinstance(expr, StrLit):
            return {}, TString

        if isinstance(expr, Var):
            if expr.name not in env:
                raise HMTypeError(f"Unbound variable '{expr.name}'", expr.span)
            return {}, self.instantiate(env[expr.name])

        if isinstance(expr, ListLit):
            elem_t: Type = self.fresh_var()
            subst: Subst = {}
            for el in expr.elements:
                s_el, t_el = self.infer(apply_subst_env(subst, env), el)
                subst = compose_subst(s_el, subst)
                s_u = self.unify(apply_subst_type(subst, elem_t), t_el, el.span)
                subst = compose_subst(s_u, subst)
            return subst, t_list(apply_subst_type(subst, elem_t))

        if isinstance(expr, TupleLit):
            subst = {}
            elem_types: List[Type] = []
            for el in expr.elements:
                s_el, t_el = self.infer(apply_subst_env(subst, env), el)
                subst = compose_subst(s_el, subst)
                elem_types.append(t_el)
            return subst, t_tuple([apply_subst_type(subst, t) for t in elem_types])

        if isinstance(expr, UnaryOp):
            s1, t1 = self.infer(env, expr.operand)
            expected = TInt if expr.op == "-" else (TFloat if expr.op == "-." else TBool)
            s2 = self.unify(t1, expected, expr.span)
            s = compose_subst(s2, s1)
            return s, apply_subst_type(s, expected)

        if isinstance(expr, BinOp):
            op_t = self._binop_type(expr.op)
            s1, t1 = self.infer(env, expr.left)
            s2, t2 = self.infer(apply_subst_env(s1, env), expr.right)
            ret_t = self.fresh_var()
            s12 = compose_subst(s2, s1)
            s3 = self.unify(
                apply_subst_type(s12, op_t),
                t_fun(apply_subst_type(s2, t1), t_fun(t2, ret_t)),
                expr.span,
            )
            s = compose_subst(s3, s12)
            return s, apply_subst_type(s, ret_t)

        if isinstance(expr, IfExpr):
            s1, t_cond = self.infer(env, expr.cond)
            s_c = self.unify(t_cond, TBool, expr.cond.span)
            s1 = compose_subst(s_c, s1)
            env1 = apply_subst_env(s1, env)
            s2, t_then = self.infer(env1, expr.then_branch)
            s12 = compose_subst(s2, s1)
            env2 = apply_subst_env(s12, env)
            s3, t_else = self.infer(env2, expr.else_branch)
            s123 = compose_subst(s3, s12)
            s4 = self.unify(apply_subst_type(s3, t_then), t_else, expr.span)
            s = compose_subst(s4, s123)
            return s, apply_subst_type(s, t_else)

        if isinstance(expr, FunExpr):
            tv = self.fresh_var()
            env2 = dict(env)
            env2[expr.param] = Scheme((), tv)
            s1, t_body = self.infer(env2, expr.body)
            return s1, t_fun(apply_subst_type(s1, tv), t_body)

        if isinstance(expr, AppExpr):
            ret_t = self.fresh_var()
            s1, t_func = self.infer(env, expr.func)
            s2, t_arg = self.infer(apply_subst_env(s1, env), expr.arg)
            s12 = compose_subst(s2, s1)
            s3 = self.unify(apply_subst_type(s2, t_func), t_fun(t_arg, ret_t), expr.span)
            s = compose_subst(s3, s12)
            return s, apply_subst_type(s, ret_t)

        if isinstance(expr, LetExpr):
            s1, t1 = self.infer(env, expr.value)
            env1 = apply_subst_env(s1, env)
            scheme = self.generalize(env1, t1)
            env2 = dict(env1)
            env2[expr.name] = scheme
            s2, t2 = self.infer(env2, expr.body)
            return compose_subst(s2, s1), t2

        if isinstance(expr, LetRecExpr):
            tv = self.fresh_var()
            env_rec = dict(env)
            env_rec[expr.name] = Scheme((), tv)
            s1, t1 = self.infer(env_rec, expr.value)
            s_u = self.unify(apply_subst_type(s1, tv), t1, expr.value.span)
            s1 = compose_subst(s_u, s1)
            env1 = apply_subst_env(s1, env)
            scheme = self.generalize(env1, apply_subst_type(s1, tv))
            env2 = dict(env1)
            env2[expr.name] = scheme
            s2, t2 = self.infer(env2, expr.body)
            return compose_subst(s2, s1), t2

        raise HMTypeError(f"Unsupported AST node: {type(expr).__name__}")


def default_type_env() -> TypeEnv:
    a, b = TVar("a"), TVar("b")
    return {
        "head": Scheme(("a",), t_fun(t_list(a), a)),
        "tail": Scheme(("a",), t_fun(t_list(a), t_list(a))),
        "null": Scheme(("a",), t_fun(t_list(a), TBool)),
        "length": Scheme(("a",), t_fun(t_list(a), TInt)),
        "fst": Scheme(("a", "b"), t_fun(t_tuple((a, b)), a)),
        "snd": Scheme(("a", "b"), t_fun(t_tuple((a, b)), b)),
        "int_to_float": Scheme((), t_fun(TInt, TFloat)),
        "float_to_int": Scheme((), t_fun(TFloat, TInt)),
        "str_len": Scheme((), t_fun(TString, TInt)),
        "to_str": Scheme(("a",), t_fun(a, TString)),
    }


def infer_type(expr: Expr, env: Optional[TypeEnv] = None) -> Scheme:
    base_env = default_type_env() if env is None else env
    inf = TypeInferencer()
    subst, typ = inf.infer(base_env, expr)
    return inf.generalize(apply_subst_env(subst, base_env), apply_subst_type(subst, typ))


@dataclass
class OptStats:
    constants_folded: int = 0
    branches_eliminated: int = 0
    peephole_rewrites: int = 0
    tail_calls_optimized: int = 0


def fold_constants(expr: Expr, stats: OptStats) -> Expr:
    if isinstance(expr, (IntLit, FloatLit, BoolLit, StrLit, Var)):
        return expr

    if isinstance(expr, ListLit):
        return ListLit(tuple(fold_constants(e, stats) for e in expr.elements), expr.span)

    if isinstance(expr, TupleLit):
        return TupleLit(tuple(fold_constants(e, stats) for e in expr.elements), expr.span)

    if isinstance(expr, UnaryOp):
        inner = fold_constants(expr.operand, stats)
        if expr.op == "-" and isinstance(inner, IntLit):
            stats.constants_folded += 1
            return IntLit(-inner.value, expr.span)
        if expr.op == "-." and isinstance(inner, FloatLit):
            stats.constants_folded += 1
            return FloatLit(-inner.value, expr.span)
        if expr.op == "not" and isinstance(inner, BoolLit):
            stats.constants_folded += 1
            return BoolLit(not inner.value, expr.span)
        return UnaryOp(expr.op, inner, expr.span)

    if isinstance(expr, BinOp):
        left = fold_constants(expr.left, stats)
        right = fold_constants(expr.right, stats)
        op = expr.op
        if isinstance(left, IntLit) and isinstance(right, IntLit):
            if op == "+":
                stats.constants_folded += 1
                return IntLit(left.value + right.value, expr.span)
            if op == "-":
                stats.constants_folded += 1
                return IntLit(left.value - right.value, expr.span)
            if op == "*":
                stats.constants_folded += 1
                return IntLit(left.value * right.value, expr.span)
            if op == "/" and right.value != 0:
                stats.constants_folded += 1
                return IntLit(int(left.value / right.value), expr.span)
            if op == "%" and right.value != 0:
                stats.constants_folded += 1
                return IntLit(left.value % right.value, expr.span)
            if op in ("==", "!=", "<", "<=", ">", ">="):
                stats.constants_folded += 1
                res = {
                    "==": left.value == right.value,
                    "!=": left.value != right.value,
                    "<": left.value < right.value,
                    "<=": left.value <= right.value,
                    ">": left.value > right.value,
                    ">=": left.value >= right.value,
                }[op]
                return BoolLit(res, expr.span)

        if isinstance(left, FloatLit) and isinstance(right, FloatLit):
            if op == "+.":
                stats.constants_folded += 1
                return FloatLit(left.value + right.value, expr.span)
            if op == "-.":
                stats.constants_folded += 1
                return FloatLit(left.value - right.value, expr.span)
            if op == "*.":
                stats.constants_folded += 1
                return FloatLit(left.value * right.value, expr.span)
            if op == "/." and right.value != 0.0:
                stats.constants_folded += 1
                return FloatLit(left.value / right.value, expr.span)
            if op in ("<.", "<=.", ">.", ">=.", "==", "!="):
                stats.constants_folded += 1
                res = {
                    "<.": left.value < right.value,
                    "<=.": left.value <= right.value,
                    ">.": left.value > right.value,
                    ">=.": left.value >= right.value,
                    "==": left.value == right.value,
                    "!=": left.value != right.value,
                }[op]
                return BoolLit(res, expr.span)

        if isinstance(left, BoolLit) and isinstance(right, BoolLit):
            if op == "&&":
                stats.constants_folded += 1
                return BoolLit(left.value and right.value, expr.span)
            if op == "||":
                stats.constants_folded += 1
                return BoolLit(left.value or right.value, expr.span)

        if isinstance(left, StrLit) and isinstance(right, StrLit) and op == "++":
            stats.constants_folded += 1
            return StrLit(left.value + right.value, expr.span)

        return BinOp(op, left, right, expr.span)

    if isinstance(expr, IfExpr):
        cond = fold_constants(expr.cond, stats)
        then_b = fold_constants(expr.then_branch, stats)
        else_b = fold_constants(expr.else_branch, stats)
        if isinstance(cond, BoolLit):
            stats.branches_eliminated += 1
            return then_b if cond.value else else_b
        return IfExpr(cond, then_b, else_b, expr.span)

    if isinstance(expr, FunExpr):
        return FunExpr(expr.param, fold_constants(expr.body, stats), expr.span)

    if isinstance(expr, AppExpr):
        return AppExpr(fold_constants(expr.func, stats), fold_constants(expr.arg, stats), expr.span)

    if isinstance(expr, LetExpr):
        return LetExpr(
            expr.name,
            fold_constants(expr.value, stats),
            fold_constants(expr.body, stats),
            expr.span,
        )

    if isinstance(expr, LetRecExpr):
        return LetRecExpr(
            expr.name,
            fold_constants(expr.value, stats),
            fold_constants(expr.body, stats),
            expr.span,
        )

    return expr


class OpCode(Enum):
    LOAD_CONST = auto()
    LOAD_LOCAL = auto()
    STORE_LOCAL = auto()
    LOAD_UPVALUE = auto()
    LOAD_GLOBAL = auto()
    MAKE_CLOSURE = auto()
    MAKE_LIST = auto()
    MAKE_TUPLE = auto()
    SLIDE = auto()
    POP = auto()

    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    MOD = auto()
    FADD = auto()
    FSUB = auto()
    FMUL = auto()
    FDIV = auto()
    CONCAT = auto()
    CONS = auto()
    APPEND = auto()
    NEG = auto()
    FNEG = auto()
    NOT = auto()
    EQ = auto()
    NEQ = auto()
    LT = auto()
    LE = auto()
    GT = auto()
    GE = auto()

    JUMP = auto()
    JUMP_IF_FALSE = auto()
    JUMP_IF_TRUE = auto()
    CALL = auto()
    TAIL_CALL = auto()
    RETURN = auto()


@dataclass(frozen=True)
class UpvalueDesc:
    is_local: bool
    index: int


@dataclass
class Instruction:
    op: OpCode
    arg: Any = None
    line: int = 0


@dataclass
class CodeObject:
    name: str
    instructions: List[Instruction]
    constants: List[Any]
    upvalues: List[UpvalueDesc]


BINOP_OPCODE: Dict[str, OpCode] = {
    "+": OpCode.ADD,
    "-": OpCode.SUB,
    "*": OpCode.MUL,
    "/": OpCode.DIV,
    "%": OpCode.MOD,
    "+.": OpCode.FADD,
    "-.": OpCode.FSUB,
    "*.": OpCode.FMUL,
    "/.": OpCode.FDIV,
    "++": OpCode.CONCAT,
    "::": OpCode.CONS,
    "@": OpCode.APPEND,
    "==": OpCode.EQ,
    "!=": OpCode.NEQ,
    "<": OpCode.LT,
    "<=": OpCode.LE,
    ">": OpCode.GT,
    ">=": OpCode.GE,
    "<.": OpCode.LT,
    "<=.": OpCode.LE,
    ">.": OpCode.GT,
    ">=.": OpCode.GE,
}


class _FnCompiler:
    def __init__(self, name: str, parent: Optional[_FnCompiler] = None, param: Optional[str] = None):
        self.name = name
        self.parent = parent
        self.instructions: List[Instruction] = []
        self.constants: List[Any] = []
        self.locals: List[str] = []
        self.upvalues: List[UpvalueDesc] = []
        if param is not None:
            self.locals.append(param)

    def add_const(self, val: Any) -> int:
        # Preserve bool vs int distinction (True == 1 in Python)
        for i, c in enumerate(self.constants):
            if type(c) is type(val) and c == val:
                return i
        self.constants.append(val)
        return len(self.constants) - 1

    def emit(self, op: OpCode, arg: Any = None, line: int = 0) -> int:
        idx = len(self.instructions)
        self.instructions.append(Instruction(op, arg, line))
        return idx

    def resolve_local(self, name: str) -> Optional[int]:
        for i in range(len(self.locals) - 1, -1, -1):
            if self.locals[i] == name:
                return i
        return None

    def add_upvalue(self, is_local: bool, index: int) -> int:
        desc = UpvalueDesc(is_local, index)
        for i, existing in enumerate(self.upvalues):
            if existing == desc:
                return i
        self.upvalues.append(desc)
        return len(self.upvalues) - 1

    def resolve_upvalue(self, name: str) -> Optional[int]:
        if self.parent is None:
            return None
        local_idx = self.parent.resolve_local(name)
        if local_idx is not None:
            return self.add_upvalue(True, local_idx)
        upval_idx = self.parent.resolve_upvalue(name)
        if upval_idx is not None:
            return self.add_upvalue(False, upval_idx)
        return None


def _peephole_optimize(code: CodeObject, stats: OptStats) -> None:
    """Peephole bytecode optimizer with jump target remapping."""
    ins = code.instructions
    changed = True
    while changed:
        changed = False
        jump_ops = {OpCode.JUMP, OpCode.JUMP_IF_FALSE, OpCode.JUMP_IF_TRUE}
        targets: Set[int] = {inst.arg for inst in ins if inst.op in jump_ops}

        for i in range(len(ins)):
            inst = ins[i]
            if inst.op in jump_ops and isinstance(inst.arg, int) and 0 <= inst.arg < len(ins):
                dest = ins[inst.arg]
                if dest.op == OpCode.JUMP and dest.arg != inst.arg:
                    inst.arg = dest.arg
                    stats.peephole_rewrites += 1
                    changed = True

            if inst.op == OpCode.CALL and i + 1 < len(ins):
                nxt = ins[i + 1]
                is_tail = nxt.op == OpCode.RETURN
                if nxt.op == OpCode.JUMP and isinstance(nxt.arg, int) and 0 <= nxt.arg < len(ins):
                    if ins[nxt.arg].op == OpCode.RETURN:
                        is_tail = True
                if is_tail:
                    inst.op = OpCode.TAIL_CALL
                    stats.tail_calls_optimized += 1
                    stats.peephole_rewrites += 1
                    changed = True

        new_ins: List[Instruction] = []
        old_to_new: Dict[int, int] = {}
        i = 0
        n = len(ins)
        removed_any = False

        while i < n:
            old_to_new[i] = len(new_ins)
            inst = ins[i]

            if inst.op == OpCode.JUMP and inst.arg == i + 1:
                stats.peephole_rewrites += 1
                removed_any = True
                i += 1
                continue

            if i + 1 < n and (i + 1) not in targets:
                nxt = ins[i + 1]
                if (inst.op == OpCode.NOT and nxt.op == OpCode.NOT) or (
                    inst.op == OpCode.NEG and nxt.op == OpCode.NEG
                ) or (
                    inst.op == OpCode.FNEG and nxt.op == OpCode.FNEG
                ):
                    old_to_new[i + 1] = len(new_ins)
                    stats.peephole_rewrites += 1
                    removed_any = True
                    i += 2
                    continue

                if inst.op == OpCode.NOT and nxt.op == OpCode.JUMP_IF_FALSE:
                    old_to_new[i + 1] = len(new_ins)
                    new_ins.append(Instruction(OpCode.JUMP_IF_TRUE, nxt.arg, nxt.line or inst.line))
                    stats.peephole_rewrites += 1
                    removed_any = True
                    i += 2
                    continue

                if inst.op == OpCode.NOT and nxt.op == OpCode.JUMP_IF_TRUE:
                    old_to_new[i + 1] = len(new_ins)
                    new_ins.append(Instruction(OpCode.JUMP_IF_FALSE, nxt.arg, nxt.line or inst.line))
                    stats.peephole_rewrites += 1
                    removed_any = True
                    i += 2
                    continue

                if inst.op == OpCode.LOAD_CONST and nxt.op == OpCode.POP:
                    old_to_new[i + 1] = len(new_ins)
                    stats.peephole_rewrites += 1
                    removed_any = True
                    i += 2
                    continue

                if inst.op == OpCode.SLIDE and nxt.op == OpCode.SLIDE:
                    old_to_new[i + 1] = len(new_ins)
                    new_ins.append(Instruction(OpCode.SLIDE, inst.arg + nxt.arg, inst.line or nxt.line))
                    stats.peephole_rewrites += 1
                    removed_any = True
                    i += 2
                    continue

            new_ins.append(inst)
            i += 1

        old_to_new[n] = len(new_ins)

        if removed_any:
            for inst in new_ins:
                if inst.op in jump_ops and isinstance(inst.arg, int):
                    inst.arg = old_to_new[inst.arg]
            ins = new_ins
            code.instructions = ins
            changed = True

    for c in code.constants:
        if isinstance(c, CodeObject):
            _peephole_optimize(c, stats)


class Compiler:
    def __init__(self, optimize: bool = True):
        self.optimize = optimize
        self.stats = OptStats()
        self._fn_counter = 0

    def compile(self, expr: Expr) -> CodeObject:
        if self.optimize:
            expr = fold_constants(expr, self.stats)
        root = _FnCompiler("<main>")
        self._compile_expr(root, expr, tail_pos=True)
        root.emit(OpCode.RETURN, line=expr.span.line)
        code = CodeObject(root.name, root.instructions, root.constants, root.upvalues)
        if self.optimize:
            _peephole_optimize(code, self.stats)
        return code

    def _compile_expr(
        self,
        fn: _FnCompiler,
        expr: Expr,
        tail_pos: bool = False,
        name_hint: Optional[str] = None,
    ) -> None:
        line = expr.span.line

        if isinstance(expr, (IntLit, FloatLit, BoolLit, StrLit)):
            idx = fn.add_const(expr.value)
            fn.emit(OpCode.LOAD_CONST, idx, line)
            return

        if isinstance(expr, Var):
            local_idx = fn.resolve_local(expr.name)
            if local_idx is not None:
                fn.emit(OpCode.LOAD_LOCAL, local_idx, line)
                return
            upval_idx = fn.resolve_upvalue(expr.name)
            if upval_idx is not None:
                fn.emit(OpCode.LOAD_UPVALUE, upval_idx, line)
                return
            fn.emit(OpCode.LOAD_GLOBAL, expr.name, line)
            return

        if isinstance(expr, ListLit):
            for el in expr.elements:
                self._compile_expr(fn, el)
            fn.emit(OpCode.MAKE_LIST, len(expr.elements), line)
            return

        if isinstance(expr, TupleLit):
            for el in expr.elements:
                self._compile_expr(fn, el)
            fn.emit(OpCode.MAKE_TUPLE, len(expr.elements), line)
            return

        if isinstance(expr, UnaryOp):
            self._compile_expr(fn, expr.operand)
            op_map = {"-": OpCode.NEG, "-.": OpCode.FNEG, "not": OpCode.NOT}
            fn.emit(op_map[expr.op], line=line)
            return

        if isinstance(expr, BinOp):
            if expr.op == "&&":
                self._compile_expr(fn, expr.left)
                j_false = fn.emit(OpCode.JUMP_IF_FALSE, -1, line)
                self._compile_expr(fn, expr.right)
                j_end = fn.emit(OpCode.JUMP, -1, line)
                fn.instructions[j_false].arg = len(fn.instructions)
                fn.emit(OpCode.LOAD_CONST, fn.add_const(False), line)
                fn.instructions[j_end].arg = len(fn.instructions)
                return
            if expr.op == "||":
                self._compile_expr(fn, expr.left)
                j_true = fn.emit(OpCode.JUMP_IF_TRUE, -1, line)
                self._compile_expr(fn, expr.right)
                j_end = fn.emit(OpCode.JUMP, -1, line)
                fn.instructions[j_true].arg = len(fn.instructions)
                fn.emit(OpCode.LOAD_CONST, fn.add_const(True), line)
                fn.instructions[j_end].arg = len(fn.instructions)
                return

            self._compile_expr(fn, expr.left)
            self._compile_expr(fn, expr.right)
            fn.emit(BINOP_OPCODE[expr.op], line=line)
            return

        if isinstance(expr, IfExpr):
            self._compile_expr(fn, expr.cond)
            j_else = fn.emit(OpCode.JUMP_IF_FALSE, -1, line)
            self._compile_expr(fn, expr.then_branch, tail_pos=tail_pos)
            j_end = fn.emit(OpCode.JUMP, -1, line)
            fn.instructions[j_else].arg = len(fn.instructions)
            self._compile_expr(fn, expr.else_branch, tail_pos=tail_pos)
            fn.instructions[j_end].arg = len(fn.instructions)
            return

        if isinstance(expr, FunExpr):
            self._fn_counter += 1
            child_name = name_hint if name_hint else f"<fun#{self._fn_counter}:{expr.param}>"
            child = _FnCompiler(child_name, parent=fn, param=expr.param)
            nested_hint = f"{name_hint}/{expr.body.param}" if (name_hint and isinstance(expr.body, FunExpr)) else None
            self._compile_expr(child, expr.body, tail_pos=True, name_hint=nested_hint)
            child.emit(OpCode.RETURN, line=expr.body.span.line)
            child_code = CodeObject(child.name, child.instructions, child.constants, child.upvalues)
            idx = fn.add_const(child_code)
            fn.emit(OpCode.MAKE_CLOSURE, idx, line)
            return

        if isinstance(expr, AppExpr):
            self._compile_expr(fn, expr.func)
            self._compile_expr(fn, expr.arg)
            if tail_pos and self.optimize:
                fn.emit(OpCode.TAIL_CALL, line=line)
                self.stats.tail_calls_optimized += 1
            else:
                fn.emit(OpCode.CALL, line=line)
            return

        if isinstance(expr, LetExpr):
            self._compile_expr(fn, expr.value, name_hint=expr.name)
            fn.locals.append(expr.name)
            self._compile_expr(fn, expr.body, tail_pos=tail_pos)
            fn.locals.pop()
            fn.emit(OpCode.SLIDE, 1, line)
            return

        if isinstance(expr, LetRecExpr):
            # Reserve local slot before compiling RHS so recursive closure can capture it
            fn.emit(OpCode.LOAD_CONST, fn.add_const(None), line)
            slot = len(fn.locals)
            fn.locals.append(expr.name)
            self._compile_expr(fn, expr.value, name_hint=expr.name)
            fn.emit(OpCode.STORE_LOCAL, slot, line)
            self._compile_expr(fn, expr.body, tail_pos=tail_pos)
            fn.locals.pop()
            fn.emit(OpCode.SLIDE, 1, line)
            return

        raise CompileError(f"Unsupported AST node in compiler: {type(expr).__name__}")


def count_instructions(code: CodeObject) -> int:
    total = len(code.instructions)
    for c in code.constants:
        if isinstance(c, CodeObject):
            total += count_instructions(c)
    return total


def disassemble(code: CodeObject, recursive: bool = True) -> str:
    """Format a CodeObject (and optionally nested closures) as human-readable bytecode."""
    sections: List[str] = []

    def _fmt_const(val: Any) -> str:
        if isinstance(val, CodeObject):
            return f"<code {val.name}>"
        return repr(val)

    def _emit_code(co: CodeObject) -> None:
        upval_str = ", ".join(
            f"{'local' if uv.is_local else 'upval'}[{uv.index}]" for uv in co.upvalues
        )
        header = (
            f"[code {co.name}] instructions={len(co.instructions)} "
            f"constants={len(co.constants)} upvalues=[{upval_str}]"
        )
        lines = [header]
        jump_ops = {OpCode.JUMP, OpCode.JUMP_IF_FALSE, OpCode.JUMP_IF_TRUE}

        for offset, inst in enumerate(co.instructions):
            line_tag = f"L{inst.line:<3d}" if inst.line > 0 else "L?  "
            op_name = inst.op.name
            if inst.arg is None:
                lines.append(f"  {offset:04d}  {line_tag}  {op_name}")
            else:
                note = ""
                if inst.op in (OpCode.LOAD_CONST, OpCode.MAKE_CLOSURE) and isinstance(inst.arg, int):
                    note = f"  ; {_fmt_const(co.constants[inst.arg])}"
                elif inst.op in jump_ops and isinstance(inst.arg, int):
                    note = f"  ; -> {inst.arg:04d}"
                elif inst.op == OpCode.LOAD_UPVALUE and isinstance(inst.arg, int) and inst.arg < len(co.upvalues):
                    uv = co.upvalues[inst.arg]
                    note = f"  ; {'local' if uv.is_local else 'upval'}[{uv.index}]"
                lines.append(f"  {offset:04d}  {line_tag}  {op_name:<15s} {inst.arg!r}{note}")

        sections.append("\n".join(lines))
        if recursive:
            for c in co.constants:
                if isinstance(c, CodeObject):
                    _emit_code(c)

    _emit_code(code)
    return "\n\n".join(sections)


class HeapObj:
    __slots__ = ("marked", "obj_id")

    def __init__(self) -> None:
        self.marked: bool = False
        self.obj_id: int = 0

    def trace(self, mark_fn: Callable[[Any], None]) -> None:
        pass


class ObjString(HeapObj):
    __slots__ = ("value",)

    def __init__(self, value: str) -> None:
        super().__init__()
        self.value = value

    def __repr__(self) -> str:
        return repr(self.value)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ObjString) and self.value == other.value


class ObjList(HeapObj):
    __slots__ = ("items",)

    def __init__(self, items: List[Any]) -> None:
        super().__init__()
        self.items = items

    def trace(self, mark_fn: Callable[[Any], None]) -> None:
        for item in self.items:
            mark_fn(item)

    def __repr__(self) -> str:
        return "[" + ", ".join(_format_value(x) for x in self.items) + "]"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ObjList) and self.items == other.items


class ObjTuple(HeapObj):
    __slots__ = ("items",)

    def __init__(self, items: Tuple[Any, ...]) -> None:
        super().__init__()
        self.items = items

    def trace(self, mark_fn: Callable[[Any], None]) -> None:
        for item in self.items:
            mark_fn(item)

    def __repr__(self) -> str:
        return "(" + ", ".join(_format_value(x) for x in self.items) + ")"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ObjTuple) and self.items == other.items


class ObjUpvalue(HeapObj):
    __slots__ = ("location", "closed", "is_open")

    def __init__(self, location: int) -> None:
        super().__init__()
        self.location: int = location
        self.closed: Any = None
        self.is_open: bool = True

    def trace(self, mark_fn: Callable[[Any], None]) -> None:
        if not self.is_open:
            mark_fn(self.closed)


class ObjClosure(HeapObj):
    __slots__ = ("code", "upvalues")

    def __init__(self, code: CodeObject, upvalues: List[ObjUpvalue]) -> None:
        super().__init__()
        self.code = code
        self.upvalues = upvalues

    def trace(self, mark_fn: Callable[[Any], None]) -> None:
        for uv in self.upvalues:
            mark_fn(uv)

    def __repr__(self) -> str:
        return f"<closure {self.code.name}>"


class ObjNative(HeapObj):
    __slots__ = ("name", "fn")

    def __init__(self, name: str, fn: Callable[[Any, "VM"], Any]) -> None:
        super().__init__()
        self.name = name
        self.fn = fn

    def __repr__(self) -> str:
        return f"<native {self.name}>"


def _format_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, ObjString):
        return val.value
    if isinstance(val, ObjList):
        return "[" + ", ".join(_format_value(x) for x in val.items) + "]"
    if isinstance(val, ObjTuple):
        return "(" + ", ".join(_format_value(x) for x in val.items) + ")"
    return str(val)


@dataclass
class GCStats:
    total_allocated: int = 0
    total_collected: int = 0
    live_objects: int = 0
    collections: int = 0
    peak_live: int = 0


class ManagedHeap:
    """Tracing Mark-and-Sweep Garbage Collector with live/collected telemetry."""

    def __init__(self, initial_threshold: int = 256) -> None:
        self.objects: List[HeapObj] = []
        self.initial_threshold = initial_threshold
        self.gc_threshold = initial_threshold
        self._next_id = 1
        self.stats = GCStats()

    def alloc(self, obj: HeapObj, root_provider: Optional[Callable[[], List[Any]]] = None) -> HeapObj:
        if root_provider is not None and len(self.objects) >= self.gc_threshold:
            self.collect(root_provider())
        obj.obj_id = self._next_id
        self._next_id += 1
        self.objects.append(obj)
        self.stats.total_allocated += 1
        self.stats.live_objects = len(self.objects)
        if self.stats.live_objects > self.stats.peak_live:
            self.stats.peak_live = self.stats.live_objects
        return obj

    def collect(self, roots: List[Any]) -> int:
        worklist: List[HeapObj] = []

        def mark(val: Any) -> None:
            if isinstance(val, HeapObj) and not val.marked:
                val.marked = True
                worklist.append(val)

        for r in roots:
            mark(r)

        while worklist:
            obj = worklist.pop()
            obj.trace(mark)

        survivors: List[HeapObj] = []
        collected = 0
        for obj in self.objects:
            if obj.marked:
                obj.marked = False
                survivors.append(obj)
            else:
                collected += 1

        self.objects = survivors
        self.stats.collections += 1
        self.stats.total_collected += collected
        self.stats.live_objects = len(survivors)
        self.gc_threshold = max(self.initial_threshold, len(survivors) * 2)
        return collected


@dataclass
class CallFrame:
    closure: ObjClosure
    ip: int
    base: int


class VM:
    def __init__(self, gc_threshold: int = 256) -> None:
        self.heap = ManagedHeap(initial_threshold=gc_threshold)
        self.stack: List[Any] = []
        self.frames: List[CallFrame] = []
        self.open_upvalues: List[ObjUpvalue] = []
        self.globals: Dict[str, Any] = {}
        self._init_builtins()

    def _roots(self) -> List[Any]:
        roots: List[Any] = []
        roots.extend(self.stack)
        for frame in self.frames:
            roots.append(frame.closure)
        roots.extend(self.open_upvalues)
        roots.extend(self.globals.values())
        return roots

    def _alloc(self, obj: HeapObj) -> Any:
        return self.heap.alloc(obj, self._roots)

    def _capture_traceback(self, native_name: Optional[str] = None) -> List[StackFrameInfo]:
        trace: List[StackFrameInfo] = []
        last_line = 0
        for frame in self.frames:
            ins = frame.closure.code.instructions
            fault_ip = max(0, min(frame.ip - 1, len(ins) - 1)) if ins else 0
            inst = ins[fault_ip] if ins else None
            line = inst.line if inst is not None else 0
            op_name = inst.op.name if inst is not None else "UNKNOWN"
            last_line = line
            trace.append(StackFrameInfo(frame.closure.code.name, line, fault_ip, op_name))
        if native_name is not None:
            trace.append(StackFrameInfo(f"<native {native_name}>", last_line, 0, "NATIVE"))
        return trace

    def _runtime_error(self, msg: str, native_name: Optional[str] = None) -> VMRuntimeError:
        return VMRuntimeError(msg, self._capture_traceback(native_name=native_name))

    def _init_builtins(self) -> None:
        def b_head(arg: Any, vm: VM) -> Any:
            if not isinstance(arg, ObjList) or len(arg.items) == 0:
                raise VMRuntimeError("head called on empty list")
            return arg.items[0]

        def b_tail(arg: Any, vm: VM) -> Any:
            if not isinstance(arg, ObjList) or len(arg.items) == 0:
                raise VMRuntimeError("tail called on empty list")
            return vm._alloc(ObjList(arg.items[1:]))

        def b_null(arg: Any, vm: VM) -> Any:
            if not isinstance(arg, ObjList):
                raise VMRuntimeError("null expects a list")
            return len(arg.items) == 0

        def b_length(arg: Any, vm: VM) -> Any:
            if not isinstance(arg, ObjList):
                raise VMRuntimeError("length expects a list")
            return len(arg.items)

        def b_fst(arg: Any, vm: VM) -> Any:
            if not isinstance(arg, ObjTuple) or len(arg.items) < 2:
                raise VMRuntimeError("fst expects a pair")
            return arg.items[0]

        def b_snd(arg: Any, vm: VM) -> Any:
            if not isinstance(arg, ObjTuple) or len(arg.items) < 2:
                raise VMRuntimeError("snd expects a pair")
            return arg.items[1]

        def b_int_to_float(arg: Any, vm: VM) -> Any:
            return float(arg)

        def b_float_to_int(arg: Any, vm: VM) -> Any:
            return int(arg)

        def b_str_len(arg: Any, vm: VM) -> Any:
            if not isinstance(arg, ObjString):
                raise VMRuntimeError("str_len expects a string")
            return len(arg.value)

        def b_to_str(arg: Any, vm: VM) -> Any:
            return vm._alloc(ObjString(_format_value(arg)))

        builtins = {
            "head": b_head,
            "tail": b_tail,
            "null": b_null,
            "length": b_length,
            "fst": b_fst,
            "snd": b_snd,
            "int_to_float": b_int_to_float,
            "float_to_int": b_float_to_int,
            "str_len": b_str_len,
            "to_str": b_to_str,
        }
        for name, fn in builtins.items():
            self.globals[name] = self.heap.alloc(ObjNative(name, fn))

    def _capture_upvalue(self, stack_index: int) -> ObjUpvalue:
        for uv in self.open_upvalues:
            if uv.location == stack_index:
                return uv
        uv = self._alloc(ObjUpvalue(stack_index))
        self.open_upvalues.append(uv)
        return uv

    def _close_upvalues(self, min_slot: int) -> None:
        remaining: List[ObjUpvalue] = []
        for uv in self.open_upvalues:
            if uv.location >= min_slot:
                uv.closed = self.stack[uv.location]
                uv.is_open = False
            else:
                remaining.append(uv)
        self.open_upvalues = remaining

    def run(self, code: CodeObject) -> Any:
        main_closure = self._alloc(ObjClosure(code, []))
        self.frames = [CallFrame(main_closure, 0, 0)]
        self.stack = []
        self.open_upvalues = []

        while self.frames:
            frame = self.frames[-1]
            ins = frame.closure.code.instructions
            inst = ins[frame.ip]
            frame.ip += 1
            op = inst.op

            if op == OpCode.LOAD_CONST:
                val = frame.closure.code.constants[inst.arg]
                if isinstance(val, str):
                    val = self._alloc(ObjString(val))
                self.stack.append(val)

            elif op == OpCode.LOAD_LOCAL:
                self.stack.append(self.stack[frame.base + inst.arg])

            elif op == OpCode.STORE_LOCAL:
                self.stack[frame.base + inst.arg] = self.stack.pop()

            elif op == OpCode.LOAD_UPVALUE:
                uv = frame.closure.upvalues[inst.arg]
                if uv.is_open:
                    self.stack.append(self.stack[uv.location])
                else:
                    self.stack.append(uv.closed)

            elif op == OpCode.LOAD_GLOBAL:
                name = inst.arg
                if name not in self.globals:
                    raise self._runtime_error(f"Undefined global '{name}'")
                self.stack.append(self.globals[name])

            elif op == OpCode.MAKE_CLOSURE:
                child_code: CodeObject = frame.closure.code.constants[inst.arg]
                upvals: List[ObjUpvalue] = []
                for desc in child_code.upvalues:
                    if desc.is_local:
                        upvals.append(self._capture_upvalue(frame.base + desc.index))
                    else:
                        upvals.append(frame.closure.upvalues[desc.index])
                closure = self._alloc(ObjClosure(child_code, upvals))
                self.stack.append(closure)

            elif op == OpCode.MAKE_LIST:
                count = inst.arg
                items = self.stack[-count:] if count > 0 else []
                if count > 0:
                    del self.stack[-count:]
                self.stack.append(self._alloc(ObjList(items)))

            elif op == OpCode.MAKE_TUPLE:
                count = inst.arg
                items = tuple(self.stack[-count:]) if count > 0 else ()
                if count > 0:
                    del self.stack[-count:]
                self.stack.append(self._alloc(ObjTuple(items)))

            elif op == OpCode.SLIDE:
                n = inst.arg
                res = self.stack.pop()
                self._close_upvalues(len(self.stack) - n)
                del self.stack[-n:]
                self.stack.append(res)

            elif op == OpCode.POP:
                self.stack.pop()

            elif op == OpCode.ADD or op == OpCode.FADD:
                b = self.stack.pop()
                a = self.stack.pop()
                self.stack.append(a + b)

            elif op == OpCode.SUB or op == OpCode.FSUB:
                b = self.stack.pop()
                a = self.stack.pop()
                self.stack.append(a - b)

            elif op == OpCode.MUL or op == OpCode.FMUL:
                b = self.stack.pop()
                a = self.stack.pop()
                self.stack.append(a * b)

            elif op == OpCode.DIV:
                b = self.stack.pop()
                a = self.stack.pop()
                if b == 0:
                    raise self._runtime_error("Integer division by zero")
                self.stack.append(int(a / b))

            elif op == OpCode.FDIV:
                b = self.stack.pop()
                a = self.stack.pop()
                if b == 0.0:
                    raise self._runtime_error("Float division by zero")
                self.stack.append(a / b)

            elif op == OpCode.MOD:
                b = self.stack.pop()
                a = self.stack.pop()
                if b == 0:
                    raise self._runtime_error("Modulo by zero")
                self.stack.append(a % b)

            elif op == OpCode.CONCAT:
                b = self.stack.pop()
                a = self.stack.pop()
                self.stack.append(self._alloc(ObjString(a.value + b.value)))

            elif op == OpCode.CONS:
                xs = self.stack.pop()
                x = self.stack.pop()
                self.stack.append(self._alloc(ObjList([x] + xs.items)))

            elif op == OpCode.APPEND:
                ys = self.stack.pop()
                xs = self.stack.pop()
                self.stack.append(self._alloc(ObjList(xs.items + ys.items)))

            elif op == OpCode.NEG or op == OpCode.FNEG:
                self.stack.append(-self.stack.pop())

            elif op == OpCode.NOT:
                self.stack.append(not self.stack.pop())

            elif op == OpCode.EQ:
                b = self.stack.pop()
                a = self.stack.pop()
                self.stack.append(type(a) is type(b) and a == b)

            elif op == OpCode.NEQ:
                b = self.stack.pop()
                a = self.stack.pop()
                self.stack.append(not (type(a) is type(b) and a == b))

            elif op == OpCode.LT:
                b = self.stack.pop()
                a = self.stack.pop()
                self.stack.append(a < b)

            elif op == OpCode.LE:
                b = self.stack.pop()
                a = self.stack.pop()
                self.stack.append(a <= b)

            elif op == OpCode.GT:
                b = self.stack.pop()
                a = self.stack.pop()
                self.stack.append(a > b)

            elif op == OpCode.GE:
                b = self.stack.pop()
                a = self.stack.pop()
                self.stack.append(a >= b)

            elif op == OpCode.JUMP:
                frame.ip = inst.arg

            elif op == OpCode.JUMP_IF_FALSE:
                if not self.stack.pop():
                    frame.ip = inst.arg

            elif op == OpCode.JUMP_IF_TRUE:
                if self.stack.pop():
                    frame.ip = inst.arg

            elif op == OpCode.CALL:
                arg = self.stack.pop()
                callee = self.stack.pop()
                if isinstance(callee, ObjNative):
                    try:
                        res = callee.fn(arg, self)
                    except VMRuntimeError as err:
                        if err.traceback:
                            raise
                        raise self._runtime_error(err.error_message, native_name=callee.name) from None
                    self.stack.append(res)
                elif isinstance(callee, ObjClosure):
                    base = len(self.stack)
                    self.stack.append(arg)
                    self.frames.append(CallFrame(callee, 0, base))
                else:
                    raise self._runtime_error(f"Attempted to call non-function: {callee!r}")

            elif op == OpCode.TAIL_CALL:
                arg = self.stack.pop()
                callee = self.stack.pop()
                self._close_upvalues(frame.base)
                if isinstance(callee, ObjNative):
                    try:
                        res = callee.fn(arg, self)
                    except VMRuntimeError as err:
                        if err.traceback:
                            raise
                        raise self._runtime_error(err.error_message, native_name=callee.name) from None
                    del self.stack[frame.base:]
                    self.frames.pop()
                    if not self.frames:
                        return res
                    self.stack.append(res)
                elif isinstance(callee, ObjClosure):
                    del self.stack[frame.base:]
                    self.stack.append(arg)
                    frame.closure = callee
                    frame.ip = 0
                else:
                    raise self._runtime_error(f"Attempted to tail-call non-function: {callee!r}")

            elif op == OpCode.RETURN:
                result = self.stack.pop()
                self._close_upvalues(frame.base)
                del self.stack[frame.base:]
                self.frames.pop()
                if not self.frames:
                    return result
                self.stack.append(result)

            else:
                raise self._runtime_error(f"Unknown opcode: {op}")

        return None

    def collect_garbage(self) -> int:
        return self.heap.collect(self._roots())


def to_python(val: Any) -> Any:
    """Convert a VM value to a native Python value for assertions."""
    if isinstance(val, ObjString):
        return val.value
    if isinstance(val, ObjList):
        return [to_python(x) for x in val.items]
    if isinstance(val, ObjTuple):
        return tuple(to_python(x) for x in val.items)
    return val


def eval_program(src: str, optimize: bool = True, gc_threshold: int = 256) -> Tuple[Scheme, Any, OptStats, GCStats]:
    ast = parse_source(src)
    scheme = infer_type(ast)
    compiler = Compiler(optimize=optimize)
    code = compiler.compile(ast)
    vm = VM(gc_threshold=gc_threshold)
    result = vm.run(code)
    return scheme, result, compiler.stats, vm.heap.stats


STD_PRELUDE = """
let id x = x in
let compose f g x = f (g x) in
let rec map f xs =
  if null xs then []
  else (f (head xs)) :: (map f (tail xs))
in
let rec filter p xs =
  if null xs then []
  else if p (head xs) then (head xs) :: (filter p (tail xs))
  else filter p (tail xs)
in
let rec fold f acc xs =
  if null xs then acc
  else fold f (f acc (head xs)) (tail xs)
in
"""


def run_verification_suite() -> None:
    t0 = time.perf_counter()
    print("=" * 72)
    print("Hindley-Milner Compiler, Algorithm W, & Tracing-GC Bytecode VM Suite")
    print("=" * 72)

    print("\n[1] Hindley-Milner Type Inference (Algorithm W) & Let-Polymorphism")
    hm_cases = [
        ("id", "fun x -> x", "forall a. a -> a"),
        ("compose", "fun f g x -> f (g x)", "forall a b c. (a -> b) -> (c -> a) -> c -> b"),
        (
            "map",
            "let rec map f xs = if null xs then [] else (f (head xs)) :: (map f (tail xs)) in map",
            "forall a b. (a -> b) -> [a] -> [b]",
        ),
        (
            "filter",
            "let rec filter p xs = if null xs then [] else if p (head xs) then (head xs) :: (filter p (tail xs)) else filter p (tail xs) in filter",
            "forall a. (a -> Bool) -> [a] -> [a]",
        ),
        (
            "fold",
            "let rec fold f acc xs = if null xs then acc else fold f (f acc (head xs)) (tail xs) in fold",
            "forall a b. (a -> b -> a) -> a -> [b] -> a",
        ),
    ]
    for label, src, expected_sig in hm_cases:
        scheme = infer_type(parse_source(src))
        actual = format_scheme(scheme)
        assert actual == expected_sig, f"{label}: expected {expected_sig}, got {actual}"
        print(f"  PASS  {label:8s} :: {actual}")

    poly_src = STD_PRELUDE + """
    let nums = [1, 2, 3, 4, 5, 6] in
    let doubled_evens = map (fun x -> x * 2) (filter (fun x -> x % 2 == 0) nums) in
    let sum_all = fold (fun a b -> a + b) 0 doubled_evens in
    let inc_then_str = compose to_str (fun n -> n + 10) in
    let strs = map inc_then_str [1, 2, 3] in
    let poly_pair = (id 42, id "ok", id true, id 3.5) in
    (sum_all, strs, poly_pair)
    """
    scheme, res, _, _ = eval_program(poly_src)
    py_res = to_python(res)
    assert py_res == (24, ["11", "12", "13"], (42, "ok", True, 3.5)), f"Unexpected: {py_res}"
    print(f"  PASS  let-polymorphism runtime -> {py_res}")
    print(f"        inferred type: {format_scheme(scheme)}")

    print("\n[2] Recursive Quicksort & Fibonacci")
    qsort_src = STD_PRELUDE + """
    let rec qsort xs =
      if null xs then []
      else
        let pivot = head xs in
        let rest = tail xs in
        let smaller = filter (fun x -> x <= pivot) rest in
        let larger = filter (fun x -> x > pivot) rest in
        (qsort smaller) @ (pivot :: (qsort larger))
    in
    qsort [38, 27, 43, 3, 9, 82, 10, 1, 99, 43, 15]
    """
    scheme, res, _, _ = eval_program(qsort_src)
    assert to_python(res) == [1, 3, 9, 10, 15, 27, 38, 43, 43, 82, 99]
    print(f"  PASS  quicksort -> {to_python(res)} :: {format_scheme(scheme)}")

    fib_src = """
    let rec fib n =
      if n <= 1 then n
      else fib (n - 1) + fib (n - 2)
    in
    let rec fib_tail n a b =
      if n == 0 then a
      else fib_tail (n - 1) b (a + b)
    in
    (fib 15, fib_tail 35 0 1)
    """
    scheme, res, opt_stats, _ = eval_program(fib_src)
    assert to_python(res) == (610, 9227465)
    print(f"  PASS  fib(15)=610, tail-recursive fib(35)=9227465 (TCO sites: {opt_stats.tail_calls_optimized})")

    print("\n[3] Nested Closures, Escaping Upvalues, & Currying")
    closure_src = """
    let make_affine a =
      let scale = a * 2 in
      fun b ->
        let offset = b + 1 in
        fun c ->
          fun x -> scale * x + offset + c
    in
    let f1 = make_affine 3 10 5 in
    let f2 = make_affine 5 0 2 in
    let apply_twice f x = f (f x) in
    let add_k k x = k + x in
    let add7 = add_k 7 in
    (f1 4, f2 4, apply_twice add7 10, (make_affine 2 3 4) 10)
    """
    scheme, res, _, _ = eval_program(closure_src)
    assert to_python(res) == (40, 43, 24, 48), f"Got {to_python(res)}"
    print(f"  PASS  4-level nested escaping closures & currying -> {to_python(res)}")

    print("\n[4] Constant Folding & Peephole Optimization Verification")
    opt_src = """
    let a = (2 + 3 * 4) + (100 - 50) / 2 in
    let b = if (true && (not (not false))) || (10 > 3) then "yes" ++ "!" else "no" in
    let c = (1.5 +. 2.5) *. 3.0 in
    let rec countdown n acc =
      if not (n == 0) then countdown (n - 1) (acc + 1)
      else acc
    in
    (a, b, c, countdown 500 0)
    """
    ast = parse_source(opt_src)
    unopt_comp = Compiler(optimize=False)
    unopt_code = unopt_comp.compile(ast)
    opt_comp = Compiler(optimize=True)
    opt_code = opt_comp.compile(ast)

    res_unopt = to_python(VM().run(unopt_code))
    res_opt = to_python(VM().run(opt_code))
    assert res_unopt == res_opt == (39, "yes!", 12.0, 500)
    n_unopt = count_instructions(unopt_code)
    n_opt = count_instructions(opt_code)
    assert n_opt < n_unopt, f"Expected fewer instructions: {n_opt} vs {n_unopt}"
    assert opt_comp.stats.constants_folded >= 7
    assert opt_comp.stats.branches_eliminated >= 1
    assert opt_comp.stats.peephole_rewrites >= 1
    print(
        f"  PASS  semantics preserved {res_opt}; instructions {n_unopt} -> {n_opt} "
        f"(folded={opt_comp.stats.constants_folded}, branches={opt_comp.stats.branches_eliminated}, "
        f"peephole={opt_comp.stats.peephole_rewrites}, tco={opt_comp.stats.tail_calls_optimized})"
    )

    print("\n[5] Type Error Rejection (Occurs Check & Mismatches)")
    bad_programs = [
        ("occurs-check self-app", "fun x -> x x", "Occurs check"),
        ("occurs-check Y-comb", "fun f -> (fun x -> f (x x)) (fun x -> f (x x))", "Occurs check"),
        ("int + bool mismatch", "1 + true", "cannot unify Int with Bool"),
        ("non-bool if cond", "if 42 then 1 else 2", "cannot unify Int with Bool"),
        ("branch type mismatch", 'if true then 1 else "hi"', "cannot unify Int with String"),
        ("heterogeneous list", '[1, 2, "three"]', "cannot unify Int with String"),
        ("calling non-function", "42 1", "cannot unify"),
        ("unbound variable", "x + 1", "Unbound variable"),
    ]
    for label, bad_src, expected_substr in bad_programs:
        try:
            infer_type(parse_source(bad_src))
        except HMTypeError as err:
            assert expected_substr in str(err), f"{label}: expected {expected_substr!r} in {err}"
            print(f"  PASS  rejected [{label}]: {err}")
        else:
            raise AssertionError(f"Expected HMTypeError for {label}")

    print("\n[6] Tracing Mark-and-Sweep Garbage Collector Stress Test")
    gc_src = """
    let rec stress n acc =
      if n == 0 then acc
      else
        let tmp_list = [n, n + 1, n + 2, n + 3] in
        let tmp_tuple = (tmp_list, ("ephemeral", (n, n * 2))) in
        let tmp_closure = (fun k -> k + head (fst tmp_tuple)) in
        stress (n - 1) (acc + tmp_closure 0)
    in
    stress 2500 0
    """
    ast = parse_source(gc_src)
    infer_type(ast)
    code = Compiler(optimize=True).compile(ast)
    vm = VM(gc_threshold=128)
    result = vm.run(code)
    expected_sum = 2500 * 2501 // 2
    assert result == expected_sum, f"Expected {expected_sum}, got {result}"
    vm.collect_garbage()
    st = vm.heap.stats
    assert st.collections >= 10, f"Expected many GC cycles, got {st.collections}"
    assert st.total_collected >= 10000, f"Expected >= 10000 collected objects, got {st.total_collected}"
    assert st.live_objects <= 32, f"Expected <= 32 live objects after sweep, got {st.live_objects}"
    print(
        f"  PASS  stress(2500) = {result} | allocated={st.total_allocated}, "
        f"collected={st.total_collected}, cycles={st.collections}, "
        f"peak_live={st.peak_live}, final_live={st.live_objects}"
    )

    print("\n[7] Bytecode Disassembler Verification")
    dis_src = (
        "let rec fact n =\n"
        "  if n <= 1 then 1\n"
        "  else n * fact (n - 1)\n"
        "in\n"
        "fact 5"
    )
    dis_ast = parse_source(dis_src)
    infer_type(dis_ast)
    dis_code = Compiler(optimize=True).compile(dis_ast)
    dis_text = disassemble(dis_code)
    assert "[code <main>]" in dis_text
    assert "[code fact]" in dis_text
    assert "MAKE_CLOSURE" in dis_text
    assert "JUMP_IF_FALSE" in dis_text
    assert "; -> " in dis_text
    assert "L3" in dis_text
    assert to_python(VM().run(dis_code)) == 120
    dis_lines = dis_text.splitlines()
    print(f"  PASS  disassembled <main> + fact ({len(dis_lines)} lines, nested closures & jump targets resolved)")

    print("\n[8] Structured Runtime Stack Traces on Deep Recursive Errors")
    div_zero_src = (
        "let safe_div a b = a / b in\n"
        "let rec descend n =\n"
        "  if n == 0 then 1 + safe_div 10 0\n"
        "  else 1 + descend (n - 1)\n"
        "in\n"
        "1 + descend 4"
    )
    try:
        eval_program(div_zero_src)
        raise AssertionError("Expected VMRuntimeError for division by zero")
    except VMRuntimeError as err:
        assert "Integer division by zero" in err.error_message
        assert len(err.traceback) == 7, f"Expected 7 frames (<main> + 5x descend + safe_div/b), got {len(err.traceback)}"
        frame_names = [f.func_name for f in err.traceback]
        assert frame_names[0] == "<main>"
        assert frame_names.count("descend") == 5
        assert frame_names[-1].startswith("safe_div")
        assert err.traceback[-1].line == 1
        assert err.traceback[-1].opcode == "DIV"
        formatted = str(err)
        assert "Traceback (most recent call last):" in formatted
        assert "line 1" in formatted and "line 6" in formatted
        print(f"  PASS  division-by-zero stack trace ({len(err.traceback)} frames): {' -> '.join(frame_names)}")

    empty_head_src = (
        "let rec peel k xs =\n"
        "  if k == 0 then 1 + head xs\n"
        "  else 1 + peel (k - 1) (tail xs)\n"
        "in\n"
        "1 + peel 2 [10, 20]"
    )
    try:
        eval_program(empty_head_src)
        raise AssertionError("Expected VMRuntimeError for head on empty list")
    except VMRuntimeError as err:
        assert "head called on empty list" in err.error_message
        frame_names = [f.func_name for f in err.traceback]
        assert frame_names[0] == "<main>"
        assert frame_names[-1] == "<native head>"
        assert any(f.line == 2 for f in err.traceback)
        assert len(err.traceback) >= 5
        print(f"  PASS  empty-list head stack trace ({len(err.traceback)} frames): {' -> '.join(frame_names)}")

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 72)
    print(f"ALL 8 VERIFICATION SUITES PASSED in {elapsed:.3f}s")
    print("=" * 72)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Hindley-Milner compiler, type inferencer (Algorithm W), bytecode disassembler, and tracing-GC VM."
    )
    parser.add_argument("--eval", dest="code", metavar="CODE", help="Evaluate a functional expression from the command line.")
    parser.add_argument("--disasm", action="store_true", help="Print readable bytecode disassembly for --eval code.")
    parser.add_argument("--type-only", action="store_true", help="Infer and print the Hindley-Milner type without executing.")
    parser.add_argument("--no-opt", action="store_true", help="Disable constant folding and peephole bytecode optimization.")
    args = parser.parse_args(argv)

    if args.code is None:
        run_verification_suite()
        return 0

    try:
        ast = parse_source(args.code)
        scheme = infer_type(ast)
        if args.type_only:
            print(format_scheme(scheme))
            return 0
        compiler = Compiler(optimize=not args.no_opt)
        code_obj = compiler.compile(ast)
        if args.disasm:
            print(disassemble(code_obj))
        result = VM().run(code_obj)
        print(f"{_format_value(result)} :: {format_scheme(scheme)}")
        return 0
    except (LexError, ParseError, HMTypeError, CompileError, VMRuntimeError) as err:
        print(str(err), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

