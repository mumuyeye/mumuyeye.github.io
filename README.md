# 学术主页

基于 [Minimal Light](https://github.com/yaoyao-liu/minimal-light)，保留原主题许可证。本机运行 `./preview.sh --port 4017`，访问 http://127.0.0.1:4017/ 。修改 _config.yml 后需重启预览。

## 更新内容

- 个人资料在 `_config.yml`，正文在 `index.md`。
- 论文配图放入 `assets/img/`。在 `_data/publications.yml` 的 main 下按展示顺序添加条目。首次添加时去掉空数组符号。可省略图片、简称和链接字段。

```yaml
main:
  - title: "论文标题"
    authors: "作者列表"
    conference: "会议或期刊名称及年份"
    conference_short: "会议简称"
    image: "/assets/img/paper.webp"
    pdf: "论文链接"
    code: "代码链接"
```

## 发布

连接个人网站仓库后，在 main 分支预览并确认修改，运行以下命令。GitHub Pages 从 main 根目录自动构建。

```sh
git add _data/publications.yml assets/img/
git diff --cached --stat
git commit -m "Update publications"
git push origin main
```
