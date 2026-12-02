SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}
def safe_int(x):
    try: return int(float(x))
    except (TypeError,ValueError,OverflowError): return None
def safe_float(x):
    try: return float(x)
    except (TypeError,ValueError,OverflowError): return None
def validate_record(record,schema=SCHEMA):
    errors=[]
    for field,rules in schema.items():
        value=record.get(field,'')
        if str(value).strip().lower() in ('','na','null','none'):
            if rules.get('required'): errors.append((field,'required'))
            continue
        typ=rules['type']; v=value
        if typ=='int': v=safe_int(value)
        elif typ=='float': v=safe_float(value)
        elif typ=='str' and not isinstance(value,str): v=None
        if v is None: errors.append((field,'type')); continue
        if 'min' in rules and v<rules['min']: errors.append((field,'min'))
        if 'max' in rules and v>rules['max']: errors.append((field,'max'))
        if 'allowed' in rules and value not in rules['allowed']: errors.append((field,'allowed'))
    return errors
