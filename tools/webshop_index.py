"""Write WebShop's search documents for a catalogue (same contents as WebShop's convert_product_file_format.py).

Usage: python tools/webshop_index.py <webshop_dir> <num_products: 1000 or 0 for the full catalogue> <out.jsonl>
then index with pyserini (scripts/gpu/webshop_setup.sh).
"""
import json
import sys

from webshop_env import import_webshop, paused_gc

webshop_dir, num_products, out_path = sys.argv[1], int(sys.argv[2]) or None, sys.argv[3]
products_path = import_webshop(webshop_dir, num_products)
from web_agent_site.engine.engine import load_products  # noqa: E402

with paused_gc():
    products, *_ = load_products(filepath=products_path)
with open(out_path, 'w') as f:
    for product in products:
        options = ', and '.join(f"{name}: {', '.join(values)}" for name, values in product['options'].items())
        contents = ' '.join([product['Title'], product['Description'], product['BulletPoints'][0], options]).lower()
        f.write(json.dumps(dict(id=product['asin'], contents=contents, product=product)) + '\n')
print(f'wrote {len(products)} documents to {out_path}')
