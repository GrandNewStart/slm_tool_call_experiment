\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{kcse2027}[2026/08/17 KCSE 2027 paper class]

\newif\ifkcse@review
\kcse@reviewtrue
\DeclareOption{review}{\kcse@reviewtrue}
\DeclareOption{final}{\kcse@reviewfalse}
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{article}}
\ProcessOptions\relax
\LoadClass[a4paper,10pt,twocolumn]{article}

\RequirePackage{iftex}
\ifPDFTeX
  \ClassError{kcse2027}{Use XeLaTeX or LuaLaTeX}{This template requires Unicode Korean support.}
\fi
\RequirePackage{kotex}
\RequirePackage{fontspec}
\IfFileExists{/Applications/Microsoft Word.app/Contents/Resources/DFonts/gulim.ttc}{
  \setmainfont[
    Path={/Applications/Microsoft Word.app/Contents/Resources/DFonts/},
    UprightFont=gulim.ttc,
    BoldFont=gulim.ttc,
    BoldFeatures={FakeBold=2}
  ]{Gulim}
  \setmainhangulfont[
    Path={/Applications/Microsoft Word.app/Contents/Resources/DFonts/},
    UprightFont=gulim.ttc,
    BoldFont=gulim.ttc,
    BoldFeatures={FakeBold=2}
  ]{Gulim}
}{\IfFileExists{C:/Windows/Fonts/gulim.ttc}{
  \setmainfont[
    Path={C:/Windows/Fonts/},
    UprightFont=gulim.ttc,
    BoldFont=gulim.ttc,
    BoldFeatures={FakeBold=2}
  ]{Gulim}
  \setmainhangulfont[
    Path={C:/Windows/Fonts/},
    UprightFont=gulim.ttc,
    BoldFont=gulim.ttc,
    BoldFeatures={FakeBold=2}
  ]{Gulim}
}{\IfFontExistsTF{Gulim}{
  \setmainfont[AutoFakeBold=2]{Gulim}
  \setmainhangulfont[AutoFakeBold=2]{Gulim}
}{
  \ClassWarningNoLine{kcse2027}{Gulim font not found; using NanumGothic fallback}
  \setmainfont{NanumGothic}
  \setmainhangulfont{NanumGothic}
}}}
\RequirePackage[a4paper,left=10mm,right=10mm,top=30mm,bottom=20mm,headheight=12pt,headsep=16mm,footskip=6mm]{geometry}
\RequirePackage{fancyhdr}
\RequirePackage{titlesec}
\RequirePackage{graphicx}
\RequirePackage{float}
\RequirePackage{booktabs}
\RequirePackage{array}
\RequirePackage{enumitem}
\RequirePackage{xcolor}
\RequirePackage{caption}
\RequirePackage[hidelinks,unicode]{hyperref}
\pdfstringdefDisableCommands{\def\textsuperscript#1{#1}}

\definecolor{KcseGray}{HTML}{4F4F4F}
\newcommand{\KcseProceedingsHeader}{KCSE 2027 제29권 제1호 (2027 한국소프트웨어공학학술대회 논문집)}

\pagestyle{fancy}
\fancyhf{}
\fancyhead[C]{\fontsize{9}{11}\selectfont\KcseProceedingsHeader}
\fancyfoot[C]{\fontsize{9}{11}\selectfont\thepage}
\renewcommand{\headrulewidth}{0pt}
\renewcommand{\footrulewidth}{0pt}

\setlength{\columnsep}{10mm}
\setlength{\parindent}{1em}
\setlength{\parskip}{0pt}
\setlength{\emergencystretch}{1em}
\AtBeginDocument{\fontsize{10}{14}\selectfont}

\titleformat{\section}{\fontsize{10}{13}\selectfont\bfseries}{\thesection.}{0.55em}{}
\titlespacing*{\section}{0pt}{8pt}{3pt}
\titleformat{\subsection}{\fontsize{10}{13}\selectfont\bfseries}{\thesubsection}{0.55em}{}
\titlespacing*{\subsection}{0pt}{6pt}{2pt}
\setlist{nosep,leftmargin=1.6em,labelsep=0.45em}
\captionsetup{font={small},labelfont=normal,labelsep=space,skip=3pt}
\renewcommand{\figurename}{그림}
\renewcommand{\tablename}{표}

\makeatletter
\newcommand{\kcse@kortitle}{[국문 논문 제목]}
\newcommand{\kcse@engtitle}{[English Paper Title]}
\newcommand{\kcse@korauthors}{}
\newcommand{\kcse@koraffiliations}{}
\newcommand{\kcse@emails}{}
\newcommand{\kcse@engauthors}{}
\newcommand{\kcse@engaffiliations}{}
\newcommand{\kcse@abstract}{}

\renewcommand{\title}[1]{\gdef\kcse@kortitle{#1}}
\newcommand{\englishtitle}[1]{\gdef\kcse@engtitle{#1}}
\newcommand{\koreanauthors}[1]{\gdef\kcse@korauthors{#1}}
\newcommand{\koreanaffiliations}[1]{\gdef\kcse@koraffiliations{#1}}
\newcommand{\emails}[1]{\gdef\kcse@emails{#1}}
\newcommand{\englishauthors}[1]{\gdef\kcse@engauthors{#1}}
\newcommand{\englishaffiliations}[1]{\gdef\kcse@engaffiliations{#1}}
\newcommand{\kcseabstract}[1]{\gdef\kcse@abstract{#1}}

\renewcommand{\maketitle}{%
  \ifkcse@review
    \hypersetup{pdftitle={\kcse@kortitle},pdfauthor={},pdfsubject={KCSE 2027 anonymous review manuscript}}%
  \else
    \hypersetup{pdftitle={\kcse@kortitle},pdfauthor={\kcse@engauthors},pdfsubject={KCSE 2027 final paper}}%
  \fi
  \twocolumn[{%
    \begin{@twocolumnfalse}
      \begin{minipage}{\textwidth}
        \centering
        \vspace*{-2mm}
        {\fontsize{16}{23}\selectfont\bfseries \kcse@kortitle\par}
        \ifkcse@review
          \vspace{5mm}
        \else
          \vspace{3.5mm}
          {\fontsize{10}{13}\selectfont \kcse@korauthors\par}
          \vspace{1.5mm}
          {\fontsize{10}{13}\selectfont \kcse@koraffiliations\par}
          \vspace{1mm}
          {\fontsize{10}{13}\selectfont \kcse@emails\par}
          \vspace{3.5mm}
        \fi
        {\fontsize{14}{20}\selectfont\bfseries \kcse@engtitle\par}
        \ifkcse@review
          \vspace{5mm}
        \else
          \vspace{3mm}
          {\fontsize{10}{13}\selectfont \kcse@engauthors\par}
          \vspace{1.5mm}
          {\fontsize{10}{13}\selectfont \kcse@engaffiliations\par}
          \vspace{4mm}
        \fi
        {\fontsize{10}{13}\selectfont\bfseries 요\hspace{1.6em}약\par}
        \vspace{1.5mm}
        \begin{minipage}{160mm}
          \fontsize{9}{13}\selectfont
          \setlength{\parindent}{1em}
          \kcse@abstract\par
        \end{minipage}
        \vspace{7mm}
      \end{minipage}
    \end{@twocolumnfalse}
  }]
}

\newcommand{\Acknowledgments}[1]{%
  \ifkcse@review\else
    \section*{감사의 글}
    #1
  \fi
}

\renewenvironment{thebibliography}[1]
  {\section*{참고문헌}%
   \fontsize{9}{11.5}\selectfont
   \list{[\arabic{enumiv}]}%
     {\settowidth\labelwidth{[#1]}%
      \leftmargin\labelwidth
      \advance\leftmargin\labelsep
      \setlength{\itemsep}{0pt}%
      \setlength{\parsep}{0pt}%
      \usecounter{enumiv}}%
   \sloppy}
  {\endlist}
\makeatother
