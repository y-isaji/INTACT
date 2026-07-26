from datetime import date
import pandas as pd
import requests
import time
import tqdm


def __keywords(key: str, contact: str) -> tuple[dict[str, str], dict[str, str]]:
    # get title in en
    header = {"User-Agent": f"LangViewDownloadBot/0.0 ({contact})"}
    apiurl = f"https://api.wikimedia.org/core/v1/wikipedia/en/page/{key}/bare"
    response = requests.get(apiurl, headers=header)
    response.raise_for_status()
    response = response.json()
    title, keyword = {"en": response["title"]}, {"en": response["key"]}

    # get response
    apiurl = f"https://api.wikimedia.org/core/v1/wikipedia/en/page/{key}/links/language"
    response = requests.get(apiurl, headers=header)
    response.raise_for_status()

    # parse response
    for data in response.json():
        title[data["code"]] = data["title"]
        keyword[data["code"]] = data["key"]
    return title, keyword


def __pageview(word: str, code: str, contact: str, s: date, e: date) -> pd.DataFrame:
    # get response
    p, q = s.strftime("%Y%m%d"), e.strftime("%Y%m%d")
    header = {"User-Agent": f"PageViewDownloadBot/0.0 {contact}"}
    dfs = []
    for access in ("desktop", "mobile-web"):
        apiurl = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/" + f"{code}.wikipedia.org/{access}/user/{word}/daily/{p}00/{q}00"
        response = requests.get(apiurl, headers=header)

        # parse response
        if response.status_code == 200:
            item_df = pd.DataFrame(response.json()["items"])
            item_df["access"] = access
            dfs.append(item_df)
        elif response.status_code == 404:
            continue
        else:
            raise RuntimeError(f"{word}-{code} failed for access={access} " f"with HTTP {response.status_code}")

    if dfs:
        return pd.concat(dfs, ignore_index=True)
    return pd.DataFrame()


def download(words: list[str], codes: list[str], contact: str, s: date, e: date) -> pd.DataFrame:
    df = pd.DataFrame()
    for word in tqdm.tqdm(words):
        start = time.time()
        title, key = __keywords(word, contact)
        for code in codes:
            if code in key.keys():
                item_df = __pageview(key[code], code, contact, s, e)
                item_df["article"] = title["en"]
                df = pd.concat([df, item_df], ignore_index=True)
                time.sleep(max(0, 1 - (time.time() - start)))
    return df
