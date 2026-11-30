# -*- coding: utf-8 -*-
"""
Cross-Component Diagnostic v0 - typed contract + deterministic validator.

Contract fields (per Qoder's recommendation):
  schema_version, entities, rules, inputs, render, acceptance
Stable IDs, no unknown fields, referential integrity, exactly one renderer,
at least one acceptance assertion.

This is an ENVIRONMENT CONTRACT, not training data and not a vision claim.
render_contract_pass / acceptance_pass only; NO visual_pass.
"""
import copy, json

SCHEMA_VERSION = 'ccd_contract_v0'
TOP_KEYS = {'schema_version', 'entities', 'rules', 'inputs', 'render', 'acceptance'}

def _nonempty(v):
    return isinstance(v, str) and bool(v.strip())

def _refs(vals, ids, ptr):
    """B1: never crash on unhashable / wrong-typed references."""
    if not isinstance(vals, list):
        return False, ptr + '_TYPE'
    for x in vals:
        if not isinstance(x, str):
            return False, ptr + '_REF_TYPE'
        if x not in ids:
            return False, ptr + '_REF'
    return True, None

def validate(obj):
    """Total function: returns (bool, reason-or-None) for every JSON value."""
    if not isinstance(obj, dict):
        return False, 'NOT_OBJECT'
    if set(obj) != TOP_KEYS:
        return False, 'FIELD_SET'
    if obj['schema_version'] != SCHEMA_VERSION:
        return False, 'SCHEMA_VERSION'
    ents, rules, inp = obj['entities'], obj['rules'], obj['inputs']
    render, acc = obj['render'], obj['acceptance']
    if not isinstance(ents, list) or not ents:
        return False, 'ENTITIES_EMPTY'
    ids = set()
    for e in ents:
        if not isinstance(e, dict) or set(e) != {'id', 'type'}:
            return False, 'ENTITY_FIELDS'
        if not _nonempty(e['id']) or not _nonempty(e['type']) or e['id'] in ids:
            return False, 'ENTITY_ID_OR_TYPE'
        ids.add(e['id'])
    if not isinstance(rules, list) or not rules:
        return False, 'RULES_EMPTY'
    seen = set()
    for r in rules:
        if not isinstance(r, dict) or set(r) != {'id', 'expr', 'entity_ids'}:
            return False, 'RULE_FIELDS'
        if not _nonempty(r['id']) or not _nonempty(r['expr']) or r['id'] in seen:
            return False, 'RULE_ID_OR_EXPR'
        seen.add(r['id'])
        ok, why = _refs(r['entity_ids'], ids, '/rules/entity_ids')
        if not ok:
            return False, why
    if not isinstance(inp, list) or not inp:
        return False, 'INPUTS_EMPTY'
    seen = set()
    for i in inp:
        if not isinstance(i, dict) or set(i) != {'id', 'type'}:
            return False, 'INPUT_FIELDS'
        if not _nonempty(i['id']) or not _nonempty(i['type']) or i['id'] in seen:
            return False, 'INPUT_ID_OR_TYPE'
        seen.add(i['id'])
    if not isinstance(render, dict) or set(render) != {'renderer', 'entity_ids'}:
        return False, 'RENDER_FIELDS'
    if render['renderer'] not in ('canvas_2d', 'dom'):
        return False, 'RENDERER_UNKNOWN'
    ok, why = _refs(render['entity_ids'], ids, '/render/entity_ids')
    if not ok:
        return False, why
    if not isinstance(acc, list) or not acc:
        return False, 'ACCEPTANCE_EMPTY'
    seen = set()
    for a in acc:
        if not isinstance(a, dict) or set(a) != {'id', 'assert'}:
            return False, 'ACCEPTANCE_FIELDS'
        if not _nonempty(a['id']) or not _nonempty(a['assert']) or a['id'] in seen:
            return False, 'ACCEPTANCE_ID_OR_ASSERT'
        seen.add(a['id'])
    return True, None

def project_logic(c):
    """Logic expert sees only entities/rules/inputs (not render/acceptance)."""
    return copy.deepcopy({'schema_version': c['schema_version'], 'entities': c['entities'],
                          'rules': c['rules'], 'inputs': c['inputs']})

def project_render(c):
    """Render expert sees render + entity ids only."""
    return copy.deepcopy({'schema_version': c['schema_version'],
                          'render': c['render'],
                          'entity_ids': [e['id'] for e in c['entities']]})

def strict_parse(text):
    if not isinstance(text, str):
        return None, 'NOT_STRING'
    def no_const(x): raise ValueError('const')
    def pairs(p):
        d = {}
        for k, v in p:
            if k in d: raise ValueError('dup')
            d[k] = v
        return d
    try:
        obj = json.loads(text, object_pairs_hook=pairs, parse_constant=no_const)
    except Exception as e:
        return None, 'JSON_' + type(e).__name__
    return obj, None
