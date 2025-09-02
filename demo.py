import os
def check_query_gallery(query_dir, gallery_dir):
    query_ids = {f.split("_")[0] for f in os.listdir(query_dir) if f.endswith(".jpg")}
    gallery_ids = {f.split("_")[0] for f in os.listdir(gallery_dir) if f.endswith(".jpg")}

    missing_ids = query_ids - gallery_ids
    if missing_ids:
        print(f"⚠️ 有 {len(missing_ids)} 个 query ID 在 gallery 中缺失: {list(missing_ids)[:10]}...")
    else:
        print("✅ 所有 query ID 都能在 gallery 中找到")


query_dir = r"/data/huilin/data/isds/reid_data/reid_data/query"
gallery_dir = r"/data/huilin/data/isds/reid_data/reid_data/bounding_box_test"
check_query_gallery(query_dir, gallery_dir)
