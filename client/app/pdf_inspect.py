"""资源受限的 PDF 检查子进程，不继承服务密钥。输入为临时 PDF 路径。"""
import json
import os
import sys


def main():
    if os.name == 'posix':
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (512*1024*1024, 512*1024*1024))
        resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024*1024, 1024*1024))
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    import pymupdf
    import re
    pages = []
    text_length = 0
    with pymupdf.open(sys.argv[1]) as doc:
        if doc.needs_pass or not 0 < len(doc) <= 500 or doc.embfile_count():
            raise ValueError('PDF 不符合单讲要求')
        # 禁止打开动作、自动执行脚本和启动外部程序，保留讲义时间戳链接。
        for xref in range(1, doc.xref_length()):
            for key in ('AA', 'JS', 'JavaScript', 'Launch', 'RichMedia'):
                if doc.xref_get_key(xref, key)[0] != 'null':
                    raise ValueError('PDF 包含主动执行内容')
            action_type = doc.xref_get_key(xref, 'S')[1]
            if action_type in ('/JavaScript', '/Launch', '/SubmitForm', '/ImportData', '/GoToR', '/RichMediaExecute'):
                raise ValueError('PDF 包含不支持的动作')
            opening = doc.xref_get_key(xref, 'OpenAction')
            if opening[0] not in ('null', 'array'):
                raise ValueError('PDF 包含打开动作')
        for page in doc:
            text = page.get_text()
            text_length += len(text)
            if text_length > 4_000_000:
                raise ValueError('PDF 内容过大')
            links = [item['uri'] for item in page.get_links() if item.get('uri')]
            for uri in links or re.findall(r'\[\d{1,3}:\d\d(?::\d\d)?\]', text):
                match = re.search(r'(?<!\d)(?:(\d{1,2}):)?(\d{1,3}):([0-5]\d)(?!\d)', uri)
                if match:
                    h, m, s = match.groups()
                    pages.append([page.number+1, int(h or 0)*3600+int(m)*60+int(s)])
                    break
        print(json.dumps({'pages': pages, 'page_count': len(doc)}))


if __name__ == '__main__':
    main()
