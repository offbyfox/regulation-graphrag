"""
텍스트 전처리 모듈
- 한국어 정규화
- 특수문자 처리
- 공백/개행 정리
"""

import re
from typing import Dict, List


class TextProcessor:
    """텍스트 전처리 클래스"""

    # 특수 기호 매핑
    SPECIAL_CHARS = {
        # 전각 문자 -> 반각 문자
        '（': '(',
        '）': ')',
        '「': '"',
        '」': '"',
        '『': '"',
        '』': '"',
        '．': '.',
        '，': ',',
        '；': ';',
        '：': ':',
    }

    # 항 번호 (①, ②, ...)
    CLAUSE_NUMBERS = [
        '①', '②', '③', '④', '⑤', '⑥', '⑦', '⑧', '⑨', '⑩',
        '⑪', '⑫', '⑬', '⑭', '⑮', '⑯', '⑰', '⑱', '⑲', '⑳'
    ]

    def __init__(self):
        """초기화"""
        pass

    def normalize_whitespace(self, text: str) -> str:
        """
        공백/개행 정규화
        
        Args:
            text: 원본 텍스트
            
        Returns:
            정규화된 텍스트
        """
        # 연속된 공백 -> 단일 공백
        text = re.sub(r' +', ' ', text)
        
        # 연속된 개행 (3개 이상) -> 2개로
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # 줄 끝 공백 제거
        text = '\n'.join(line.rstrip() for line in text.split('\n'))
        
        return text

    def normalize_special_chars(self, text: str) -> str:
        """
        특수문자 정규화
        
        Args:
            text: 원본 텍스트
            
        Returns:
            정규화된 텍스트
        """
        for old, new in self.SPECIAL_CHARS.items():
            text = text.replace(old, new)
        
        return text

    def normalize_amendment_tags(self, text: str) -> str:
        """
        개정 태그 정규화
        예: <개정 2015.9.1., 2023.12.26.> -> [개정 2015.9.1., 2023.12.26.]
        
        Args:
            text: 원본 텍스트
            
        Returns:
            정규화된 텍스트
        """
        # <개정 ...> 패턴
        text = re.sub(
            r'<개정\s+([\d.,\s]+)>',
            r'[개정 \1]',
            text
        )
        
        # <신설 ...> 패턴
        text = re.sub(
            r'<신설\s+([\d.,\s]+)>',
            r'[신설 \1]',
            text
        )
        
        # <삭제 ...> 패턴
        text = re.sub(
            r'<삭제\s+([\d.,\s]+)>',
            r'[삭제 \1]',
            text
        )
        
        return text

    def extract_clause_number(self, text: str) -> int:
        """
        항 번호 추출 (①, ②, ... -> 1, 2, ...)
        
        Args:
            text: 항 텍스트
            
        Returns:
            항 번호 (없으면 0)
        """
        for i, clause_char in enumerate(self.CLAUSE_NUMBERS, start=1):
            if text.strip().startswith(clause_char):
                return i
        return 0

    def remove_clause_number(self, text: str) -> str:
        """
        항 번호 제거
        예: "① 학생은..." -> "학생은..."
        
        Args:
            text: 항 텍스트
            
        Returns:
            항 번호 제거된 텍스트
        """
        for clause_char in self.CLAUSE_NUMBERS:
            if text.strip().startswith(clause_char):
                return text.strip()[1:].strip()
        return text.strip()

    def split_by_clauses(self, text: str) -> List[str]:
        """
        조문 텍스트를 항별로 분리

        Args:
            text: 조문 전체 텍스트

        Returns:
            항 리스트
        """
        # 항 번호 패턴 찾기 (①, ②, ③, ...)
        # 항 번호가 나타나는 모든 위치를 찾음
        clause_positions = []
        for clause_num in self.CLAUSE_NUMBERS:
            # 텍스트에서 항 번호의 모든 위치 찾기
            pos = 0
            while True:
                pos = text.find(clause_num, pos)
                if pos == -1:
                    break
                # 항 번호 앞이 공백이거나 시작이거나, 줄바꿈인 경우만 유효한 항 번호로 간주
                if pos == 0 or text[pos-1] in [' ', '\n', '\t', ')']:
                    clause_positions.append((pos, clause_num))
                pos += 1

        if not clause_positions:
            # 항이 없는 경우 빈 리스트 반환
            return []

        # 위치순으로 정렬
        clause_positions.sort(key=lambda x: x[0])

        clauses = []
        for i, (pos, clause_num) in enumerate(clause_positions):
            # 다음 항 번호 위치까지 또는 끝까지
            if i < len(clause_positions) - 1:
                end_pos = clause_positions[i + 1][0]
            else:
                end_pos = len(text)

            # 항 내용 추출 (항 번호 포함)
            clause_text = text[pos:end_pos].strip()
            if clause_text:
                clauses.append(clause_text)

        return clauses

    def clean_text(self, text: str) -> str:
        """
        전체 텍스트 정리 파이프라인

        Args:
            text: 원본 텍스트

        Returns:
            정리된 텍스트
        """
        # 1. 개정 태그 정규화 (특수문자 변환 전에 먼저 처리)
        text = self.normalize_amendment_tags(text)

        # 2. 특수문자 정규화
        text = self.normalize_special_chars(text)

        # 3. 공백/개행 정규화
        text = self.normalize_whitespace(text)

        return text

    def extract_amendment_dates(self, text: str) -> List[str]:
        """
        개정 날짜 추출
        예: [개정 2015.9.1., 2023.12.26.] -> ['2015.9.1.', '2023.12.26.']
        
        Args:
            text: 텍스트
            
        Returns:
            날짜 리스트
        """
        dates = []
        
        # [개정 ...] 패턴에서 날짜 추출
        pattern = r'\[개정\s+([\d.,\s]+)\]'
        matches = re.findall(pattern, text)
        
        for match in matches:
            # 날짜 분리 (쉼표 기준)
            date_parts = [d.strip() for d in match.split(',') if d.strip()]
            dates.extend(date_parts)
        
        return dates


if __name__ == "__main__":
    # 테스트 코드는 scripts/test_text_processor.py로 이동
    pass
