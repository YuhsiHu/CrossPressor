"""Shared accounting and timing helpers for the paired benchmark."""


def _accounting(items):
    return {
        "blocks": len(items),
        "q_tokens": sum(item["q_tokens"] for item in items),
        "kv_tokens": sum(item["kv_tokens"] for item in items),
        "qk_product": sum(
            item["q_tokens"] * item["kv_tokens"] for item in items
        ),
        "stride_histogram": {
            str(stride): sum(item["kv_stride"] == stride for item in items)
            for stride in sorted({item["kv_stride"] for item in items})
        },
    }


def _set_mode(zipmatch, mode):
    aliases = {"crosspressor": "view_layer_staggered"}
    routing = aliases.get(mode, mode)
    if routing not in {"exact", "fixed", "view_staggered",
                       "layer_staggered", "view_layer_staggered"}:
        raise ValueError(f"unknown mode {mode!r}")
    zipmatch.kv_compression_enabled = routing != "exact"
    zipmatch.kv_beta = 1.5
    zipmatch.kv_routing_mode = "fixed" if routing == "exact" else routing


def _elapsed(events, key):
    return sum(item[key][0].elapsed_time(item[key][1])
               for item in events if key in item)
