"""Regenerate the small synthetic Foody-shaped fixtures used by the crawler tests.

These files imitate the *structure* of Foody pages/API responses (initData,
initDataReviews, gallery and listing JSON). All names, IDs, users and texts are
invented; they never enter a research database. Run:  python tests/fixtures/make_fixtures.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def dotnet_date(day):
    return f'/Date({1704067200000 + day * 86400000})/'  # 2024-01-01 + day


def venue(district_id=11, restaurant_id=990001, total_review=8, price=(25000, 55000)):
    return {'RestaurantID': restaurant_id, 'DistrictID': district_id, 'Name': 'Quán Thử Nghiệm',
            'Address': '1 Đường Giả Lập', 'District': 'Synthetic district', 'MetaDescription': 'Mô tả tổng hợp cho kiểm thử',
            'LstCategory': [{'Id': 2, 'Name': 'Café/Dessert', 'CategoryGroupKey': 'food'}],
            'PriceMin': price[0], 'PriceMax': price[1], 'TotalReview': total_review, 'TotalPictures': 3,
            'PictureModel': {'FullSizeImageUrl': 'https://images.example.invalid/cover.jpg'},
            'IsInactive': False, 'RestaurantStatus': 1, 'Latitude': 10.0, 'Longtitude': 106.0, 'Cuisines': []}


def reviews(restaurant_id=990001, n=8):
    items = [{'Id': 880000 + i, 'Type': 1, 'IsDraft': False, 'ResId': restaurant_id, 'AvgRating': 6.0 + (i % 5),
              'CreatedDate': dotnet_date(i), 'Description': f'Nhận xét tổng hợp {i}', 'Title': f'Tiêu đề {i}',
              'Url': f'/binh-luan/synthetic-{i}', 'TotalPictures': 1, 'Owner': {'Id': 770000 + i},
              'Pictures': [{'Url': f'https://images.example.invalid/review-{i}.jpg'}]} for i in range(n)]
    return {'ResId': restaurant_id, 'Items': items, 'Total': n, 'LastId': items[-1]['Id'] if items else None, 'Count': 10}


def page(data, review_payload):
    widget = '' if review_payload is None else f'var initDataReviews = {json.dumps(review_payload, ensure_ascii=False)};\n'
    return ('<!DOCTYPE html><html><head><title>Quán Thử Nghiệm | Foody.vn</title></head><body><script>\n'
            f'var initData = {json.dumps(data, ensure_ascii=False)};\n{widget}</script></body></html>\n')


def main():
    (HERE / 'foody_venue_page.html').write_text(page(venue(), reviews()), encoding='utf-8')
    zero = venue(restaurant_id=990002, total_review=0)
    (HERE / 'foody_zero_review_page.html').write_text(page(zero, None), encoding='utf-8')
    gallery = {'success': True, 'total': 3,
               'data': [{'Id': 660000 + i, 'MediaType': 0, 'Title': f'Ảnh {i}', 'CreatedOn': dotnet_date(i),
                         'FullSizeImageUrl': f'https://images.example.invalid/gallery-{i}.jpg'} for i in range(3)]}
    (HERE / 'foody_gallery.json').write_text(json.dumps(gallery, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    listing = {'searchUrl': '/ho-chi-minh/dia-diem?page=50', 'totalResult': 1000,
               'searchItems': [{'Id': 990100 + i, 'DistrictId': 11, 'DetailUrl': f'/ho-chi-minh/synthetic-{i}',
                                'SubItems': [{'Id': 990200 + i, 'DistrictId': 11, 'DetailUrl': f'/ho-chi-minh/synthetic-branch-{i}'}] if i == 0 else []}
                               for i in range(3)]}
    (HERE / 'foody_listing_page.json').write_text(json.dumps(listing, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('fixtures written to', HERE)


if __name__ == '__main__':
    main()
