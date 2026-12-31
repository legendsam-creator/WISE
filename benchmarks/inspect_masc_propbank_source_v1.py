"""Acquire and inventory expanded MASC PropBank source without exporting text."""
from __future__ import annotations
import argparse, hashlib, json, re, urllib.parse, urllib.request, zipfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath

PAGE = "https://anc.org/data/masc/downloads/data-download/"
TARGET = "Propbank-original-format.zip"

class Anchors(HTMLParser):
    def __init__(self):
        super().__init__(); self.links=[]; self.href=None; self.text=[]
    def handle_starttag(self, tag, attrs):
        if tag.lower()=="a": self.href=dict(attrs).get("href"); self.text=[]
    def handle_data(self, data):
        if self.href is not None: self.text.append(data)
    def handle_endtag(self, tag):
        if tag.lower()=="a" and self.href is not None:
            self.links.append((self.href," ".join(" ".join(self.text).split())))
            self.href=None; self.text=[]

def resolve_archive():
    req=urllib.request.Request(PAGE,headers={"User-Agent":"WISE-research/1.0"})
    with urllib.request.urlopen(req,timeout=30) as response:
        html=response.read().decode("utf-8",errors="replace"); page=response.geturl()
    parser=Anchors(); parser.feed(html)
    for href,label in parser.links:
        absolute=urllib.parse.urljoin(page,href)
        basename=PurePosixPath(urllib.parse.urlparse(absolute).path).name.casefold()
        if basename==TARGET.casefold() or ("propbank" in label.casefold() and "88k" in label.casefold()):
            return absolute
    raise RuntimeError("Official MASC page did not expose the 88K PropBank archive link")

def download(url,destination):
    req=urllib.request.Request(url,headers={"User-Agent":"WISE-research/1.0"})
    digest=hashlib.sha256(); size=0
    with urllib.request.urlopen(req,timeout=60) as response, destination.open("wb") as out:
        while True:
            chunk=response.read(1024*1024)
            if not chunk: break
            size+=len(chunk)
            if size>600*1024*1024: raise ValueError("archive exceeds 600 MiB safety limit")
            digest.update(chunk); out.write(chunk)
        final=response.geturl()
    return {"requested_url":url,"final_url":final,"size_bytes":size,"sha256":digest.hexdigest()}

def inspect(path):
    extensions=Counter(); docs=set(); prop_files=instances=malformed=0
    roles=Counter(); tree_files=real_tokens=placeholders=0
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            if item.is_dir(): continue
            suffix=PurePosixPath(item.filename).suffix.casefold()
            extensions[suffix or "<none>"]+=1
            if suffix==".prop":
                prop_files+=1
                for raw in archive.read(item).decode("utf-8").splitlines():
                    line=raw.strip()
                    if not line: continue
                    fields=line.split()
                    if len(fields)<6: malformed+=1; continue
                    docs.add(fields[0]); instances+=1
                    for field in fields[6:]:
                        if "-" in field:
                            role=field.rsplit("-",1)[-1]
                            if re.fullmatch(r"(?:ARG[0-9]|ARGM-[A-Z]+|ARGA|LINK-[A-Z]+)",role): roles[role]+=1
            if suffix in {".mrg",".ptb",".tree"}:
                tree_files+=1
                content=archive.read(item).decode("utf-8",errors="strict")
                if "[WORD]" in content: placeholders+=1
                else: real_tokens+=1
    return {"file_count":sum(extensions.values()),"extensions":dict(sorted(extensions.items())),
            "prop_files":prop_files,"prop_document_count":len(docs),"predicate_instances":instances,
            "role_label_counts":dict(sorted(roles.items())),"malformed_prop_lines":malformed,
            "tree_files":tree_files,"tree_files_with_real_tokens":real_tokens,
            "tree_files_with_word_placeholders":placeholders,"document_ids_exported":False}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--report",type=Path,required=True); args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True); url=resolve_archive()
    archive_path=args.output_dir/TARGET; metadata=download(url,archive_path)
    report={"schema":"WISE.MASCPropBankSourceInspection.v1",
            "source":"MASC-PROPBANK-ORIG 88K-word PropBank annotation","source_page":PAGE,
            "license":"MASC corpus CC BY 3.0; preserve attribution and check per-file restrictions",
            "archive":metadata,"inspection":inspect(archive_path),
            "raw_text_exported":False,"document_ids_exported":False}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2,sort_keys=True)+"\\n",encoding="utf-8")
    print(json.dumps(report,indent=2,sort_keys=True))

if __name__=="__main__": main()
