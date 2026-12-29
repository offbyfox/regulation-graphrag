"""
Neo4j 연결 및 CRUD 모듈

Neo4j 데이터베이스와의 연결을 관리하고
기본적인 CRUD 작업을 수행합니다.
"""

from neo4j import GraphDatabase
from typing import List, Dict, Optional, Any
import logging


class Neo4jConnector:
    """Neo4j 데이터베이스 연결 및 기본 작업 클래스"""

    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "hakchick_password",
    ):
        """
        Neo4j 연결 초기화

        Args:
            uri: Neo4j Bolt URI
            user: 사용자명
            password: 비밀번호
        """
        self.uri = uri
        self.user = user
        self.password = password
        self.driver = None
        self.logger = logging.getLogger(__name__)

    def connect(self):
        """Neo4j 데이터베이스 연결"""
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            # 연결 테스트
            with self.driver.session() as session:
                result = session.run("RETURN 1 AS num")
                result.single()
            self.logger.info(f"Neo4j 연결 성공: {self.uri}")
            return True
        except Exception as e:
            self.logger.error(f"Neo4j 연결 실패: {e}")
            return False

    def close(self):
        """Neo4j 연결 종료"""
        if self.driver:
            self.driver.close()
            self.logger.info("Neo4j 연결 종료")

    def execute_query(
        self, query: str, parameters: Optional[Dict[str, Any]] = None
    ) -> List[Dict]:
        """
        Cypher 쿼리 실행

        Args:
            query: Cypher 쿼리 문자열
            parameters: 쿼리 파라미터

        Returns:
            쿼리 결과 리스트
        """
        if not self.driver:
            raise RuntimeError("Neo4j 연결이 없습니다. connect()를 먼저 호출하세요.")

        with self.driver.session() as session:
            result = session.run(query, parameters or {})
            return [record.data() for record in result]

    def create_node(
        self, label: str, properties: Dict[str, Any]
    ) -> Optional[Dict]:
        """
        노드 생성

        Args:
            label: 노드 레이블 (예: "Article", "Chapter")
            properties: 노드 속성 딕셔너리

        Returns:
            생성된 노드 정보
        """
        query = f"""
        CREATE (n:{label} $properties)
        RETURN n
        """
        try:
            result = self.execute_query(query, {"properties": properties})
            if result:
                return result[0]
            return None
        except Exception as e:
            self.logger.error(f"노드 생성 실패: {e}")
            return None

    def get_node(self, label: str, property_name: str, property_value: Any) -> Optional[Dict]:
        """
        노드 조회

        Args:
            label: 노드 레이블
            property_name: 조회할 속성 이름
            property_value: 조회할 속성 값

        Returns:
            노드 정보 또는 None
        """
        query = f"""
        MATCH (n:{label} {{{property_name}: $value}})
        RETURN n
        """
        try:
            result = self.execute_query(query, {"value": property_value})
            if result:
                return result[0]
            return None
        except Exception as e:
            self.logger.error(f"노드 조회 실패: {e}")
            return None

    def update_node(
        self,
        label: str,
        property_name: str,
        property_value: Any,
        updates: Dict[str, Any],
    ) -> bool:
        """
        노드 업데이트

        Args:
            label: 노드 레이블
            property_name: 식별 속성 이름
            property_value: 식별 속성 값
            updates: 업데이트할 속성 딕셔너리

        Returns:
            성공 여부
        """
        # SET 절 생성
        set_clauses = [f"n.{key} = ${key}" for key in updates.keys()]
        set_clause = ", ".join(set_clauses)

        query = f"""
        MATCH (n:{label} {{{property_name}: $id_value}})
        SET {set_clause}
        RETURN n
        """
        try:
            params = {"id_value": property_value, **updates}
            result = self.execute_query(query, params)
            return len(result) > 0
        except Exception as e:
            self.logger.error(f"노드 업데이트 실패: {e}")
            return False

    def delete_node(self, label: str, property_name: str, property_value: Any) -> bool:
        """
        노드 삭제 (관계도 함께 삭제)

        Args:
            label: 노드 레이블
            property_name: 식별 속성 이름
            property_value: 식별 속성 값

        Returns:
            성공 여부
        """
        query = f"""
        MATCH (n:{label} {{{property_name}: $value}})
        DETACH DELETE n
        """
        try:
            self.execute_query(query, {"value": property_value})
            return True
        except Exception as e:
            self.logger.error(f"노드 삭제 실패: {e}")
            return False

    def create_relationship(
        self,
        from_label: str,
        from_property: str,
        from_value: Any,
        to_label: str,
        to_property: str,
        to_value: Any,
        rel_type: str,
        rel_properties: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        관계 생성

        Args:
            from_label: 시작 노드 레이블
            from_property: 시작 노드 식별 속성
            from_value: 시작 노드 식별 값
            to_label: 종료 노드 레이블
            to_property: 종료 노드 식별 속성
            to_value: 종료 노드 식별 값
            rel_type: 관계 타입
            rel_properties: 관계 속성

        Returns:
            성공 여부
        """
        query = f"""
        MATCH (a:{from_label} {{{from_property}: $from_value}})
        MATCH (b:{to_label} {{{to_property}: $to_value}})
        CREATE (a)-[r:{rel_type}]->(b)
        """
        if rel_properties:
            props_str = ", ".join([f"r.{k} = ${k}" for k in rel_properties.keys()])
            query += f"\nSET {props_str}"
        query += "\nRETURN r"

        try:
            params = {
                "from_value": from_value,
                "to_value": to_value,
                **(rel_properties or {}),
            }
            result = self.execute_query(query, params)
            return len(result) > 0
        except Exception as e:
            self.logger.error(f"관계 생성 실패: {e}")
            return False

    def clear_database(self) -> bool:
        """
        데이터베이스 전체 삭제 (주의!)

        Returns:
            성공 여부
        """
        query = "MATCH (n) DETACH DELETE n"
        try:
            self.execute_query(query)
            self.logger.info("데이터베이스 전체 삭제 완료")
            return True
        except Exception as e:
            self.logger.error(f"데이터베이스 삭제 실패: {e}")
            return False

    def get_node_count(self, label: Optional[str] = None) -> int:
        """
        노드 개수 조회

        Args:
            label: 특정 레이블의 노드만 카운트 (None이면 전체)

        Returns:
            노드 개수
        """
        if label:
            query = f"MATCH (n:{label}) RETURN count(n) AS count"
        else:
            query = "MATCH (n) RETURN count(n) AS count"

        try:
            result = self.execute_query(query)
            return result[0]["count"] if result else 0
        except Exception as e:
            self.logger.error(f"노드 개수 조회 실패: {e}")
            return 0

    def get_relationship_count(self, rel_type: Optional[str] = None) -> int:
        """
        관계 개수 조회

        Args:
            rel_type: 특정 타입의 관계만 카운트 (None이면 전체)

        Returns:
            관계 개수
        """
        if rel_type:
            query = f"MATCH ()-[r:{rel_type}]->() RETURN count(r) AS count"
        else:
            query = "MATCH ()-[r]->() RETURN count(r) AS count"

        try:
            result = self.execute_query(query)
            return result[0]["count"] if result else 0
        except Exception as e:
            self.logger.error(f"관계 개수 조회 실패: {e}")
            return 0

    def __enter__(self):
        """Context manager 진입"""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager 종료"""
        self.close()
